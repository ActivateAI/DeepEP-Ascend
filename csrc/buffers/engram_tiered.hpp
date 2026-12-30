#pragma once

#include <array>
#include <cerrno>
#include <cstdio>
#include <tuple>
#include <cstring>
#include <system_error>
#include <sys/mman.h>
#include <sys/stat.h>

#include <torch_npu/csrc/aten/common/from_blob.h>

#include "engram_layout.hpp"
#include "../utils/tensor.hpp"
#include "../kernels/comm/api.hpp"
#include "../kernels/engram/engram_tiered.hpp"

namespace deep_ep {

// Adapted from AutoKernel dt950 (4aaa869), Apache-2.0. Cold, single-session
// images only. The caller coordinates writes and registration across ranks.
class TieredEngram {
    comm::Context& ctx;
    const std::vector<int> rows, hot;
    const int width, max_tokens, entries, packs;
    const EngramImageLayout layout;
    std::vector<int64_t> hot_offsets;
    int64_t layer_bytes = 0;
    uint8_t* host = nullptr;
    HostTieredDdrPtrs addresses{};
    std::array<int, EngramImageLayout::max_chunks> order{};
    int registered = 0;
    enum class State { Empty, Mapped, Ready, InUse, Closing, Closed };
    State state = State::Empty;
    std::vector<int> valid_rows;
    TieredKernelCache kernel_cache;
    torch::Tensor sf_backing;
    std::vector<torch::Tensor> tags;

    static_assert(EngramImageLayout::max_chunks == std::size(HostTieredDdrPtrs{}.ptrs));

    void map_file(int fd) {
        EP_HOST_ASSERT(state == State::Empty);
        struct stat st{};
        EP_HOST_ASSERT(fstat(fd, &st) == 0 and S_ISREG(st.st_mode) and st.st_size == layout.bytes);
        void* ptr = mmap(nullptr, layout.bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (ptr == MAP_FAILED)
            throw std::system_error(errno, std::generic_category(), "Engram mmap");
        host = static_cast<uint8_t*>(ptr);
        state = State::Mapped;
    }

    void* hot_data(int layer) const {
        return math::advance_ptr<void>(ctx.local_rdma_storage_ptr, hot_offsets[layer] * width);
    }

    void* hot_sf(int layer) const {
        return math::advance_ptr<void>(ctx.buffer, layer_bytes * rows.size() + hot_offsets[layer] * packs * sizeof(sf_pack_t));
    }

    void populate(int layer, const torch::Tensor& tag) {
        const auto count = hot[layer];
        if (not count)
            return;
        EP_HOST_ASSERT(tag.is_contiguous() and (tag.is_cpu() or tag.device().type() == TORCH_DEVICE_NPU) and
                       tag.scalar_type() == torch::kInt and tag.dim() == 1 and tag.numel() == count * ctx.num_ranks);
        // Only the owner of a slot stages its data. Copy a bounded batch at a time.
        const auto local = tag.narrow(0, ctx.rank_idx * count, count).cpu();
        const auto* ids = local.data_ptr<int>();
        const int batch = std::min(count, (64 << 20) / width);
        const auto sf_bytes = packs * sizeof(sf_pack_t);
        std::vector<uint8_t> data(batch * width), sf(batch * sf_bytes);
        for (int start = 0; start < count;) {
            const int n = std::min(batch, count - start);
            for (int i = 0; i < n; ++ i) {
                const int64_t g = ids[start + i];
                EP_HOST_ASSERT(g >= 0 and g < rows[layer] * ctx.num_ranks);
                EP_HOST_ASSERT(g % tag.numel() == ctx.rank_idx * count + start + i);
                std::memcpy(data.data() + i * width, host + layout.weights[layer] + g * width, width);
                std::memcpy(sf.data() + i * sf_bytes, host + layout.scales[layer] + g * sf_bytes, sf_bytes);
            }
            ACL_CHECK(aclrtMemcpy(math::advance_ptr<void>(hot_data(layer), int64_t(start) * width),
                                  n * width, data.data(), n * width, ACL_MEMCPY_HOST_TO_DEVICE));
            ACL_CHECK(aclrtMemcpy(math::advance_ptr<void>(hot_sf(layer), start * sf_bytes),
                                  n * sf_bytes, sf.data(), n * sf_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
            start += n;
        }
    }

public:
    TieredEngram(comm::Context& context, const std::vector<int>& full, const std::vector<int>& cached,
                 int hidden, int tokens, int per_token, int sf_packs, const std::vector<int>& logical = {}):
        ctx(context), rows(full), hot(cached), width(hidden), max_tokens(tokens), entries(per_token), packs(sf_packs),
        layout(rows, ctx.num_ranks, width, packs) {
        EP_HOST_ASSERT(ctx.num_ranks == ctx.hcomm_context->num_scaleup_ranks);
        EP_HOST_ASSERT(rows.size() == hot.size() and entries > 0 and max_tokens > 0);
        EP_HOST_ASSERT(int64_t(max_tokens) * entries <= INT_MAX and entries <= INT_MAX / width);
        EP_HOST_ASSERT(logical.empty() or logical.size() == rows.size());
        int64_t total_hot = 0;
        for (size_t l = 0; l < rows.size(); ++ l) {
            EP_HOST_ASSERT(hot[l] >= 0 and hot[l] <= rows[l]);
            const int capacity = rows[l] * ctx.num_ranks;
            valid_rows.push_back(logical.empty() ? capacity : logical[l]);
            EP_HOST_ASSERT(valid_rows.back() > 0 and valid_rows.back() <= capacity);
            hot_offsets.push_back(total_hot);
            total_hot += hot[l];
        }
        layer_bytes = int64_t(max_tokens) * entries * width;
        EP_HOST_ASSERT(total_hot * width <= ctx.num_rdma_storage_bytes);
        EP_HOST_ASSERT(layer_bytes <= ctx.num_gpu_buffer_bytes / rows.size());
        EP_HOST_ASSERT(layer_bytes * rows.size() + total_hot * packs * sizeof(sf_pack_t) <= ctx.num_gpu_buffer_bytes);
        sf_backing = torch::empty({int64_t(rows.size()), int64_t(max_tokens) * entries * packs},
                                  torch::TensorOptions().dtype(torch::kInt16).device(TORCH_DEVICE_NPU));
    }

    TieredEngram(const TieredEngram&) = delete;
    TieredEngram& operator=(const TieredEngram&) = delete;
    ~TieredEngram() noexcept {
        if (not host)
            return;
        try {
            if (state == State::InUse)
                ACL_CHECK(aclrtSynchronizeDevice());
            close();
        } catch (const std::exception& error) {
            // Never unmap pages that a device may still access.
            std::fprintf(stderr, "DeepEP: retaining unsafe Engram mapping until process exit: %s\n", error.what());
        }
    }

    // The owner has drained device work and all peers, or no kernel has been issued.
    void close() {
        state = State::Closing;
        while (registered > 0) {
            const int c = order[registered - 1];
            auto* address = host + c * EngramImageLayout::chunk_bytes;
            const auto status = aclrtHostUnregister(address);
            if (status != ACL_SUCCESS)
                throw std::runtime_error(std::format("Engram rank {} unregister chunk {} at {} failed: {}",
                                                     ctx.rank_idx, c, static_cast<void*>(address), int(status)));
            --registered;
        }
        if (host and munmap(host, layout.bytes) != 0)
            throw std::system_error(errno, std::generic_category(), "Engram munmap");
        host = nullptr;
        state = State::Closed;
    }

    void abort_init() {
        EP_HOST_ASSERT(state != State::InUse);
        close();
    }

    void write(int fd, const std::vector<torch::Tensor>& data, const std::vector<torch::Tensor>& sf) {
        EP_HOST_ASSERT(not host and data.size() == rows.size() and sf.size() == rows.size());
        map_file(fd);
        if (ctx.rank_idx == 0) {
            std::memset(host, 0, width);
            std::memset(host + width, 127, packs * sizeof(sf_pack_t));
        }
        for (size_t l = 0; l < rows.size(); ++ l) {
            auto copy = [&](const torch::Tensor& src, uint64_t offset, int columns, torch::ScalarType type) {
                EP_HOST_ASSERT(src.device().is_cpu() and src.is_contiguous() and src.scalar_type() == type);
                EP_HOST_ASSERT(src.dim() == 2 and src.size(0) == rows[l] and src.size(1) == columns);
                auto* dst = host + offset + ctx.rank_idx * src.nbytes();
                const auto* input = static_cast<const uint8_t*>(src.data_ptr());
                std::memcpy(dst, input, src.nbytes());
                const size_t stride = columns * src.element_size();
                for (const size_t pos : {size_t(0), size_t(src.nbytes() - stride)})
                    EP_HOST_ASSERT(std::memcmp(dst + pos, input + pos, stride) == 0);
            };
            copy(data[l], layout.weights[l], width, torch::kFloat8_e4m3fn);
            copy(sf[l], layout.scales[l], packs, torch::kInt16);
        }
    }

    // Read a known pattern through the actual DDR kernel before loading a full checkpoint.
    void probe(int fd) {
        map_file(fd);
        attach({torch::Tensor()});
        const auto ids = torch::zeros({1, 1, 1}, torch::TensorOptions().dtype(torch::kInt).device(TORCH_DEVICE_NPU));
        auto [data, sf] = fetch(ids, 0, true);
        ACL_CHECK(aclrtSynchronizeDevice());
        const auto bytes = data.view(torch::kUInt8).cpu();
        const auto scales = sf.cpu();
        EP_HOST_ASSERT((bytes == 42).all().item<bool>() and (scales == 0x2a2a).all().item<bool>());
        close();
    }

    // All writers must have completed before any rank starts registration.
    std::vector<torch::Tensor> attach(const std::vector<torch::Tensor>& hot_tags) {
        EP_HOST_ASSERT(state == State::Mapped and hot_tags.size() == rows.size());
        constexpr auto chunk = EngramImageLayout::chunk_bytes;
        const int chunks = int((layout.bytes + chunk - 1) / chunk);
        try {
            for (int i = 0; i < chunks; ++ i) {
                const int c = (ctx.rank_idx + i) % chunks;
                const auto offset = c * chunk;
                void* dev = nullptr;
                const auto status = aclrtHostRegister(host + offset, std::min(chunk, layout.bytes - offset),
                                                     ACL_HOST_REGISTER_MAPPED, &dev);
                if (status != ACL_SUCCESS)
                    throw std::runtime_error(std::format("Engram rank {} registration failed at chunk {}: {}",
                                                        ctx.rank_idx, c, int(status)));
                order[registered++] = c;
                addresses.ptrs[c] = reinterpret_cast<uint64_t>(dev);
                EP_HOST_ASSERT(dev != nullptr);
            }
            tags = hot_tags;
            for (size_t l = 0; l < rows.size(); ++ l) {
                // CPU-generated tags already contain the local slice. Upload once,
                // after staging the rows, and share that tensor with hit accounting.
                populate(l, tags[l]);
                if (hot[l] and tags[l].is_cpu())
                    tags[l] = tags[l].to(torch::Device(TORCH_DEVICE_NPU));
            }
            ACL_CHECK(aclrtSynchronizeDevice());
            state = State::Ready;
            return tags;
        } catch (...) {
            close();
            throw;
        }
    }

    std::tuple<torch::Tensor, torch::Tensor> fetch(const torch::Tensor& indices, int l, bool column_major) {
        EP_HOST_ASSERT((state == State::Ready or state == State::InUse) and l >= 0 and l < rows.size());
        EP_HOST_ASSERT(indices.device().type() == TORCH_DEVICE_NPU and indices.is_contiguous() and
                       indices.scalar_type() == torch::kInt and indices.dim() == 3 and indices.size(0) == rows.size());
        EP_HOST_ASSERT(indices.size(1) <= max_tokens and indices.size(2) == entries);
        const int n = int(indices.size(1));
        const int64_t token_stride = column_major ? 1 : entries * packs;
        const int64_t hidden_stride = column_major ? n : 1;
        auto* dst = math::advance_ptr<void>(ctx.buffer, l * layer_bytes);
        auto data = at_npu::native::from_blob(
            dst, {int64_t(n), int64_t(entries) * width}, [owner = ctx.hcomm_context->memory](void*) {},
            torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(TORCH_DEVICE_NPU));
        auto sf = sf_backing[l].as_strided({n, entries * packs}, {token_stride, hidden_stride});
        if (n > 0) {
            state = State::InUse;
            launch_engram_fetch_tiered_layer(
                kernel_cache, hot_data(l), dst, indices.data_ptr<int>() + int64_t(l) * n * entries, ctx.workspace,
                ctx.hcomm_context->device_context, hot_sf(l), sf.data_ptr(),
                hot[l] ? tags[l].data_ptr<int>() : nullptr, addresses, layout.weights[l], layout.scales[l],
                token_stride, hidden_stride, hot[l], valid_rows[l],
                ctx.rank_idx, ctx.num_ranks, width, packs, entries, n, max_tokens,
                int(runtime->get_num_ubuf_bytes_per_vec_core()), runtime->get_num_vec_cores());
        }
        return {data, sf};
    }
};

}  // namespace deep_ep

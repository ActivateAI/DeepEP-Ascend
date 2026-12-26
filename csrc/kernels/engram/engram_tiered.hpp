#pragma once

#include <algorithm>
#include <cstdint>
#include <format>
#include <string>
#include <tuple>
#include <vector>

#include <deep_jit/utils/str.hpp>

#include <deep_ep/common/compiled.hpp>
#include <deep_ep/common/exception.hpp>
#include <deep_ep/common/math.hpp>
#include <deep_ep/layout/engram/tiered.hpp>

#include "../../runtime/jit.hpp"

namespace deep_ep {

// Adapted from AutoKernel dt950 (4aaa869), Apache-2.0.
using HostTieredDdrPtrs = TieredDdrPtrs;

// One cache per buffer. Rank count, width, packs, entries and token capacity
// are immutable. Batch length and physical layer offsets are launch arguments.
struct TieredKernelCache {
    decltype(jit->compile("", "")) kernel{};
    std::tuple<int, int, int, int> specialization{};
};

static void launch_engram_fetch_tiered_layer(
    TieredKernelCache& cache,
    void* layer_storage, void* layer_fetched,
    int* layer_indices, void* workspace,
    void* device_context, void* layer_sf, void* layer_fetched_sf,
    int* hot_tags, const HostTieredDdrPtrs& ddr_ptrs,
    const uint64_t& ddr_storage_base, const uint64_t& ddr_sf_base,
    const int64_t& sf_token_stride, const int64_t& sf_hidden_stride,
    const int& num_hot_entries_per_rank, const int& num_global_rows,
    const int& rank_idx, const int& num_scaleup_ranks, const int& num_hidden_bytes,
    const int& num_sf_packs, const int& num_entries_per_token,
    const int& num_tokens, const int& num_max_tokens,
    const int& num_ub_bytes, const int& num_vec_cores) {
    EP_HOST_ASSERT(num_ub_bytes > 0 and num_vec_cores > 0);

    const auto num_stage_bytes = math::align(num_hidden_bytes, kNumUbAlignmentBytes) +
                                 math::align<int>(num_sf_packs * sizeof(sf_pack_t), kNumUbAlignmentBytes);
    const auto num_mte_stages = std::min(8, num_ub_bytes / num_stage_bytes);
    EP_HOST_ASSERT(num_mte_stages > 0);

    const auto key = std::tuple{num_vec_cores, num_mte_stages, num_hot_entries_per_rank, runtime->get_npu_arch()};
    if (not cache.kernel or cache.specialization != key) {
        cache.kernel = jit->compile("engram_fetch_tiered_layer", std::format(R"(
#include <deep_ep/impls/engram/engram_tiered.hpp>

using namespace deep_ep;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&engram_fetch_tiered_layer_impl<{}, {}, {}, {}, {}, {}, {}, {}>);
}}
)", num_scaleup_ranks, num_hidden_bytes, num_sf_packs,
        num_entries_per_token, num_max_tokens, num_vec_cores,
        num_mte_stages, num_hot_entries_per_rank));
        cache.specialization = key;
    }

    jit->launch(
        cache.kernel, {.num_blocks = num_vec_cores, .num_ubuf_bytes = num_ub_bytes},
        layer_storage, layer_fetched, layer_indices, workspace,
        device_context,
        static_cast<sf_pack_t*>(layer_sf), static_cast<sf_pack_t*>(layer_fetched_sf),
        hot_tags, ddr_ptrs, ddr_storage_base, ddr_sf_base,
        sf_token_stride, sf_hidden_stride,
        num_tokens, rank_idx, num_global_rows);
}

}  // namespace deep_ep

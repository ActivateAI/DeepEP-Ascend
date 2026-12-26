#pragma once

#include <climits>

#include <deep_ep/common/compiled.hpp>
#include <deep_ep/layout/engram/workspace.hpp>
#include <deep_ep/layout/engram/tiered.hpp>
#include <deep_ep/layout/common/context.hpp>
#include <deep_ep/common/error.hpp>
#include <deep_ep/common/math.hpp>

#include <kernel_operator.h>
#include <c_api/asc_simd.h>

namespace deep_ep {

// Adapted from AutoKernel dt950 (4aaa869), Apache-2.0.
template <int kNumScaleupRanks, int kNumHiddenBytes, int kNumSFPacks,
          int kNumEntriesPerToken, int kNumMaxTokens, int kNumVecCores,
          int kNumMTEStages, int kNumHotEntriesPerRank>
__global__ __vector__ void engram_fetch_tiered_layer_impl(
    __gm__ uint8_t* layer_storage, __gm__ uint8_t* layer_fetched,
    __gm__ int* layer_indices, __gm__ void* workspace,
    __gm__ void* device_context_ptr, __gm__ sf_pack_t* layer_sf,
    __gm__ sf_pack_t* layer_fetched_sf, __gm__ int* hot_tags,
    const TieredDdrPtrs ddr_ptrs,
    const uint64_t ddr_storage_base, const uint64_t ddr_sf_base,
    const int64_t sf_token_stride, const int64_t sf_hidden_stride,
    const int num_tokens, const int rank_idx, const int num_global_rows) {
    AscendC::InitSocState();
    EP_STATIC_ASSERT(kNumScaleupRanks > 0 and kNumScaleupRanks <= kNumMaxScaleupRanks);
    EP_STATIC_ASSERT(kNumMaxTokens > 0 and kNumEntriesPerToken > 0);
    EP_STATIC_ASSERT(kNumHotEntriesPerRank >= 0);
    EP_STATIC_ASSERT(static_cast<int64_t>(kNumMaxTokens) * kNumEntriesPerToken +
                     static_cast<int64_t>(math::max(1, kNumMTEStages - 1)) * kNumVecCores <= INT_MAX);
    EP_DEVICE_ASSERT(0 <= num_tokens and num_tokens <= kNumMaxTokens);

    constexpr int kNumSFBytes = kNumSFPacks * sizeof(sf_pack_t);
    constexpr int kNumAlignedHiddenBytes = math::align(kNumHiddenBytes, kNumUbAlignmentBytes);
    constexpr int kNumBytesPerStage = kNumAlignedHiddenBytes + math::align(kNumSFBytes, kNumUbAlignmentBytes);
    constexpr int kTotalHotEntries = kNumScaleupRanks * kNumHotEntriesPerRank;

    const auto vec_core_idx = static_cast<int>(AscendC::GetBlockIdx());
    auto* device_context = static_cast<__gm__ layout::DeviceContext*>(device_context_ptr);
    auto& engram_workspace = *static_cast<__gm__ layout::EngramWorkspace*>(workspace);
    const auto ub = reinterpret_cast<__ubuf__ uint8_t*>(0);
    const auto num_entries = num_tokens * kNumEntriesPerToken;
    const auto domain_start = layout::get_scaleup_domain_start_rank<kNumScaleupRanks>(rank_idx);

    #pragma unroll
    for (int stage_idx = 0; stage_idx < kNumMTEStages; ++ stage_idx)
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage_idx));

    const auto issue_load = [=, &engram_workspace](const int& entry_idx, const uint8_t& stage_idx) __aicore__ {
        if (entry_idx >= num_entries)
            return;

        const auto global_idx = AscendC::ReadGmByPassDCache(layer_indices + entry_idx);
        const auto ub_entry = math::advance_ptr<__ubuf__ uint8_t>(
            ub, static_cast<int64_t>(stage_idx) * kNumBytesPerStage);

        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage_idx));
        if (global_idx >= num_global_rows)
            record_error_and_trap(layout::DeviceContext::get_error_status(*device_context), layout::kInvalidCommMetadata);
        if (global_idx >= 0 and global_idx < num_global_rows) {
            bool is_hot = false;
            int hot_scaleup_rank = 0;
            int hot_local_idx = 0;
            if constexpr (kNumHotEntriesPerRank > 0) {
                const int hot_slot = global_idx % kTotalHotEntries;
                const int cached_tag = *(hot_tags + hot_slot);
                if (cached_tag == global_idx) {
                    is_hot = true;
                    hot_scaleup_rank = hot_slot / kNumHotEntriesPerRank - domain_start;
                    hot_local_idx = hot_slot % kNumHotEntriesPerRank;
                }
            }
            if (is_hot) {
                const auto local_entry = math::advance_ptr<__gm__ uint8_t>(
                    layer_storage, static_cast<int64_t>(hot_local_idx) * kNumHiddenBytes);
                asc_copy_gm2ub_align(
                    ub_entry,
                    layout::get_sym_ptr(engram_workspace.barrier_signals, *device_context, local_entry, hot_scaleup_rank),
                    kNumHiddenBytes
                );
                if constexpr (kNumSFPacks > 0) {
                    const auto local_sf = layer_sf + static_cast<int64_t>(hot_local_idx) * kNumSFPacks;
                    asc_copy_gm2ub_align(
                        math::advance_ptr<__ubuf__ sf_pack_t>(ub_entry, kNumAlignedHiddenBytes),
                        layout::get_sym_ptr(engram_workspace.barrier_signals, *device_context, local_sf, hot_scaleup_rank),
                        kNumSFBytes
                    );
                }
            } else {
                const uint64_t storage_off = ddr_storage_base + static_cast<uint64_t>(global_idx) * kNumHiddenBytes;
                auto* ddr_entry = reinterpret_cast<__gm__ uint8_t*>(
                    ddr_ptrs.ptrs[storage_off >> kTieredDdrChunkShift]) + (storage_off & kTieredDdrChunkMask);
                asc_copy_gm2ub_align(ub_entry, ddr_entry, kNumHiddenBytes);
                if constexpr (kNumSFPacks > 0) {
                    const uint64_t sf_off = ddr_sf_base + static_cast<uint64_t>(global_idx) * kNumSFBytes;
                    auto* ddr_sf = reinterpret_cast<__gm__ sf_pack_t*>(
                        reinterpret_cast<__gm__ uint8_t*>(ddr_ptrs.ptrs[sf_off >> kTieredDdrChunkShift]) + (sf_off & kTieredDdrChunkMask));
                    asc_copy_gm2ub_align(
                        math::advance_ptr<__ubuf__ sf_pack_t>(ub_entry, kNumAlignedHiddenBytes),
                        ddr_sf,
                        kNumSFBytes
                    );
                }
            }
        } else {
            // Neutral row instead of stale bytes from a previous replay.
            const auto zero = reinterpret_cast<__gm__ uint8_t*>(ddr_ptrs.ptrs[0]);
            asc_copy_gm2ub_align(ub_entry, zero, kNumHiddenBytes);
            asc_copy_gm2ub_align(math::advance_ptr<__ubuf__ sf_pack_t>(ub_entry, kNumAlignedHiddenBytes),
                                reinterpret_cast<__gm__ sf_pack_t*>(zero + kNumHiddenBytes), kNumSFBytes);
        }
        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(stage_idx));
    };

    #pragma unroll
    for (int stage_idx = 0; stage_idx < kNumMTEStages - 1; ++ stage_idx) {
        issue_load(
            vec_core_idx + stage_idx * kNumVecCores,
            static_cast<uint8_t>(stage_idx));
    }

    uint8_t stage_idx = 0;
    for (int entry_idx = vec_core_idx; entry_idx < num_entries; entry_idx += kNumVecCores) {
        const auto load_stage_idx = static_cast<uint8_t>(
            (stage_idx + kNumMTEStages - 1) % kNumMTEStages);
        issue_load(
            entry_idx + (kNumMTEStages - 1) * kNumVecCores,
            load_stage_idx);

        const auto ub_entry = math::advance_ptr<__ubuf__ uint8_t>(
            ub, static_cast<int64_t>(stage_idx) * kNumBytesPerStage);

        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(stage_idx));
        asc_copy_ub2gm_align(
            math::advance_ptr<__gm__ uint8_t>(
                layer_fetched, static_cast<int64_t>(entry_idx) * kNumHiddenBytes),
            ub_entry,
            kNumHiddenBytes
        );

        if constexpr (kNumSFPacks > 0) {
            const auto token_idx = entry_idx / kNumEntriesPerToken;
            const auto token_entry_idx = entry_idx % kNumEntriesPerToken;
            const auto sf_dst = layer_fetched_sf +
                token_idx * sf_token_stride +
                token_entry_idx * kNumSFPacks * sf_hidden_stride;
            const auto ub_sf = math::advance_ptr<__ubuf__ sf_pack_t>(ub_entry, kNumAlignedHiddenBytes);
            asc_copy_ub2gm_align(
                sf_dst, ub_sf,
                kNumSFPacks, sizeof(sf_pack_t),
                static_cast<uint8_t>(ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV),
                sf_hidden_stride * sizeof(sf_pack_t), sizeof(sf_pack_t)
            );
        }

        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(stage_idx));
        stage_idx = (stage_idx + 1) % kNumMTEStages;
    }
}

}  // namespace deep_ep

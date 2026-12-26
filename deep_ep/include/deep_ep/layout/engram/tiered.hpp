#pragma once

#include <cstdint>

namespace deep_ep {

// Shared host, JIT launch and device ABI. Each pointer maps a separate registration.
inline constexpr int kTieredDdrMaxChunks = 16;
inline constexpr int kTieredDdrChunkShift = 34;
inline constexpr uint64_t kTieredDdrChunkSize = 1ULL << kTieredDdrChunkShift;
inline constexpr uint64_t kTieredDdrChunkMask = kTieredDdrChunkSize - 1;
struct TieredDdrPtrs {
    uint64_t ptrs[kTieredDdrMaxChunks];
};
static_assert(sizeof(TieredDdrPtrs) == 128 && alignof(TieredDdrPtrs) == alignof(uint64_t));

}  // namespace deep_ep

#pragma once

#include <climits>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "../../deep_ep/include/deep_ep/layout/engram/tiered.hpp"

namespace deep_ep {

// All ranks map the same image. Each device has its own registration addresses.
struct EngramImageLayout {
    static constexpr uint64_t chunk_bytes = kTieredDdrChunkSize;
    static constexpr int max_chunks = kTieredDdrMaxChunks;
    static constexpr uint64_t limit = chunk_bytes * max_chunks;
    std::vector<uint64_t> weights, scales;
    uint64_t bytes = 0;

    EngramImageLayout(const std::vector<int>& rows, int ranks, int width, int packs) {
        if (rows.empty() or ranks <= 0 or width <= 0 or width > 2048 or width % 128 != 0 or
            packs != width / 64 or chunk_bytes % width != 0)
            throw std::invalid_argument("Engram requires FP8 power-of-two rows, 128..2048 bytes and D/64 int16 scales");
        // Page zero is a neutral row for masked indices (zero bytes and unit UE8M0).
        bytes = 4096;
        auto append = [&](std::vector<uint64_t>& offsets, int stride) {
            for (const auto n: rows) {
                if (n <= 0 or n > INT_MAX / ranks)
                    throw std::invalid_argument("Engram global row count is out of int32 range");
                bytes = (bytes + 4095) & ~4095ULL;
                offsets.push_back(bytes);
                bytes += static_cast<uint64_t>(n) * ranks * stride;
                if (bytes > limit)
                    throw std::length_error("Engram DDR image exceeds 16 x 16 GiB");
            }
        };
        append(weights, width);
        append(scales, packs * 2);
        bytes = (bytes + (1 << 21) - 1) & ~((1ULL << 21) - 1);
    }
};

}  // namespace deep_ep

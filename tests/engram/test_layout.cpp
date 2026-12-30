// Host-only. Run with c++ -std=c++20 tests/engram/test_layout.cpp -o /tmp/engram-layout.
#include <cassert>
#include "../../csrc/buffers/engram_layout.hpp"

int main() {
    using deep_ep::EngramImageLayout;
    const EngramImageLayout layout({256, 512}, 8, 256, 4);
    assert(layout.weights[0] == 4096);
    assert(layout.weights[1] == 4096 + 8 * 256 * 256);
    assert(layout.scales[0] == 4096 + 8 * 768 * 256);
    assert(layout.scales[1] == layout.scales[0] + 8 * 256 * 8);
    assert(layout.bytes == (1 << 21));
    const EngramImageLayout boundary({1 << 23}, 8, 256, 4);
    assert(boundary.scales.front() == EngramImageLayout::chunk_bytes + 4096);
    for (const int n: {-1, 0, 1 << 27, INT_MAX}) {
        try {
            EngramImageLayout invalid({n}, 8, 256, 4);
            assert(false);
        } catch (const std::logic_error&) {}
    }
    try {
        EngramImageLayout invalid({4}, 8, 384, 6);
        assert(false);
    } catch (const std::invalid_argument&) {}
}

#pragma once
#include "common.h"

namespace astra::AF_TARGET {
#ifdef AF_AMX
struct TileScope {
    TileScope() {
        struct alignas(64) Config {
            unsigned char control[16] = {1};
            uint16_t cols[16] = {64, 64, 64, 64, 64, 64, 64, 64};
            unsigned char rows[16] = {16, 16, 16, 16, 16, 16, 16, 16};
        };
        static_assert(sizeof(Config) == 64);
        static constexpr Config cfg{};
        _tile_loadconfig(&cfg);
    }
    ~TileScope() { _tile_release(); }
};
#else
struct TileScope {};
#endif

}

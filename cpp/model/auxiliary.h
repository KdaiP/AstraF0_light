#pragma once
#include "weights.h"
#include <array>

namespace astra {

struct DirectionWeights {
#include "direction_weights.h"
    struct Filters {
        alignas(64) float first[80 * 16], second[80 * 16], last[48 * 16];
        Filters();
    };
    static const Filters &expanded();
};

struct CalibrationWeights {
#include "cal_weights.h"
    alignas(64) static constexpr auto local = [] {
        std::array<float, 20 * 16> a{};
        for (int k = 0; k < 20 * 16; ++k)
            a[k] = float(w0[k]);
        return a;
    }();
};

struct BackgroundWeights {
#include "background_weights.h"
};
}

#pragma once
#include "weights.h"
#include <cmath>
#include <algorithm>

namespace astra::AF_TARGET {
[[gnu::noinline]] static void correct_pitch(float *hz, const float *c, int m) {
#include "pitch_weights.h"
    if (m < 3)
        return;
    int strong = c[0] > .50f, changing = 0;
    for (int i = 1; i < m; ++i) {
        strong += c[i] > .50f;
        changing +=
            c[i] > .30f && c[i - 1] > .30f && std::abs(hz[i] - hz[i - 1]) > .017f * hz[i - 1];
    }
    float dense = float(strong) / m - .6f, rate = float(changing) / (m - 1);
    float bend = gain[0] + gain[9] * dense + gain[11] * rate;
    float tilt = gain[1] + gain[10] * dense + gain[12] * rate;
    float left = hz[0];
    for (int j = 1; j + 1 < m; ++j) {
        float f = hz[j], l = left;
        left = f;
        if (f <= 55.f || f >= 900.f || c[j] <= .3f || c[j - 1] <= .3f || c[j + 1] <= .3f)
            continue;
        float a = (l - f) / f, b = (hz[j + 1] - f) / f;
        if (std::abs(a) >= .04f || std::abs(b) >= .04f)
            continue;
        float curve = a + b, slope = b - a;
        float u = c[j] - .8f, v = f / 200.f - 1.f;
        float d = curve * (bend + (gain[2] + gain[13] * u) * u + gain[5] * 50.f * std::abs(curve) +
                           gain[6] * 30.f * std::abs(slope) + (gain[7] + gain[17] * v) * v);
        d += slope * (tilt + (gain[3] + gain[14] * u) * u + (gain[8] + gain[18] * v) * v);
        d += gain[4] * (a * (c[j - 1] - c[j]) + b * (c[j + 1] - c[j]));
        d += (.01f * gain[16] - gain[15] * slope) * (c[j - 1] - c[j + 1]);
        hz[j] = std::clamp(f + f * std::clamp(d, -.004f, .004f), MinHz, MaxHz);
    }
}

}

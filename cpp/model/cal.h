#pragma once
#include "kernels/activation.h"
#include "auxiliary.h"

namespace astra::AF_TARGET {
static void calibrate(const float *f, float *c, int m, const float *p, Team &team) {
    using W = CalibrationWeights;
    float total = 0, level = 0, sustained = 0, coverage = 0;
    for (int i = 0; i < m; i++) {
        total += p[i];
        level += p[i] * p[i] * p[i];
        coverage += p[i] > .22f;
        if (i > 0 && i + 1 < m && std::abs(f[i + 1] - f[i - 1]) < .04f * f[i])
            sustained += p[i];
    }
    float clarity = level / (total + .000025f * m);
    float sustain = m > 2 ? sustained / std::max(.02f * m, total) * m / (m - 2) : 0;
    float common[16];
    const float wide[] = {total / m, clarity, coverage / m, sustain};
    for (int k = 0; k < 16; k++) {
        float r = W::b0[k];
        for (int j = 0; j < 4; j++)
            r += wide[j] * W::w0[(j + 20) * 16 + k];
        common[k] = r;
    }
    team.ranges(m, 32, [=, &common](int first, int end, int) {
        for (int i = first; i < end; i++) {
            float base = c[i];
            if (p[i] < .006f || p[i] > .85f || base < -1.819f || base > 1.601f) {
                c[i] = sigmoid(base - .84729786f);
                continue;
            }
            const float raw = p[2 * m + i];
            float inverse = 1.f / f[i];
            auto support = [&](int near) {
                return p[near] * std::max(0.f, 1.f - 5.f * std::abs(f[near] * inverse - 1.f));
            };
            float features[20] = {raw * .25f,
                                  base * .5f,
                                  p[i],
                                  support(i >= 6 ? i - 6 : i),
                                  support(i + 6 < m ? i + 6 : i),
                                  .5f * std::min(5.f, p[m + i]) - 1.f,
                                  std::min(2.f, f[i] / 300.f),
                                  std::min(1.2f, f[i] / 165.f)};
            for (int gap : {1, 3}) {
                int a = i >= gap ? i - gap : i;
                int b = i + gap < m ? i + gap : i;
                float left =
                    std::max(0.f, 1.f - .5f * std::abs(f[a] * inverse - 1) / (.035f + .01f * gap));
                float right =
                    std::max(0.f, 1.f - .5f * std::abs(f[b] * inverse - 1) / (.035f + .01f * gap));
                int offset = 5 + 3 * gap;
                features[offset] = p[a];
                features[offset + 1] = p[b];
                features[offset + 2] = left;
                features[offset + 3] = right;
                features[offset + 4] = p[a] * left;
                features[offset + 5] = p[b] * right;
            }
            alignas(64) float hidden[16];
            std::copy_n(common, 16, hidden);
            for (int j = 0; j < 20; j++)
#pragma omp simd
                for (int k = 0; k < 16; k++)
                    hidden[k] += features[j] * W::local[j * 16 + k];
            float score = relu_dot16(hidden, W::w1, W::b1);
            float z = base + .65f * std::clamp(score + .35f - base, -2.f, 2.f);
            c[i] = sigmoid(z - .84729786f);
        }
    });
}

}

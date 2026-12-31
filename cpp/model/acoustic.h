#pragma once
#include "parallel.h"
#include "timing.h"
#include "weights.h"
#include <cmath>

namespace astra::AF_TARGET {
inline void refine_acoustic(const float *x, int n, float *f, float *c, Team &team, float *scratch) {
    constexpr int W = 224;
    int m = frame_count(n);
    struct Fit {
        float alt;
        float mismatch;
    };
    auto fit = [&](int t) -> Fit {
        float hz = f[t];
        if (c[t] < .19f || hz < 50.f || hz > 900.f)
            return {};
        int mult = std::max(1, int(hz * 0.005f + .5f));
        float guess = float(sample_rate) * mult / hz;
        int k = int(guess + .5f), start = t * hop_length - (W + k) / 2;
        if (start < 1 || start + W + k >= n)
            return {};
        const float *a = x + start, *b = a + k;
        float diff = 0, grad = 0, dot = 0, energy = 0;
#pragma omp simd reduction(+ : diff, grad, dot, energy)
        for (int j = 0; j < W; ++j) {
            float du = a[j] - b[j];
            float g = (a[j + 1] - a[j - 1] + b[j + 1] - b[j - 1]) * .25f;
            diff += du * du;
            grad += g * g;
            dot += du * g;
            energy += a[j] * a[j] + b[j] * b[j];
        }
        if (hz >= 2 * MinHz && (mult % 2 ? diff > energy : diff < .20f * energy)) {
            int pair = int(2 * sample_rate / hz + .5f);
            constexpr int count = 192;
            int offset = t * hop_length - (count + pair) / 2;
            if (offset >= 0 && offset + count + pair <= n) {
                const float *u = x + offset;
                float power = 0, cross = 0, delta = 0;
#pragma omp simd reduction(+ : power, cross, delta)
                for (int j = 0; j < count; ++j) {
                    float left = u[j], right = u[j + pair];
                    power += left * left + right * right;
                    cross += (left + right) * u[j + pair / 2];
                    delta += (left - right) * (left - right);
                }
                if (delta < .045f * power && cross < -.16f * power) {
                    return {-1.f, 0.f};
                }
            }
        }
        if (grad < 1e-18f || diff > .35f * energy)
            return {};
        float dt = dot / grad;
        float mismatch = std::max(0.f, diff - dot * dt) / (energy + 1e-20f);
        if (std::abs(dt) > 2.f || mismatch > 0.18f)
            return {};
        float alt = float(sample_rate) * mult / (k + dt);
        return {alt, mismatch};
    };
    const bool parallel = team.size() > 1 && m >= 96;
    if (parallel)
        team.ranges(m - 2, 16, [&](int first, int end, int) {
            for (int t = first + 1; t <= end; ++t) {
                Fit v = fit(t);
                scratch[t] = v.alt;
                scratch[m + t] = v.mismatch;
            }
        });
    team.finish();

    int last_valid = -1, run = 0;
    float proposal = 0, support = 0;
    for (int t = 1; t < m - 1; ++t) {
        float last = f[t - 1], hz = f[t], next = f[t + 1];

        auto [alt, mismatch] = parallel ? Fit{scratch[t], scratch[m + t]} : fit(t);
        if (alt <= 0) {
            if (alt < 0)
                f[t] = hz * .5f;
            continue;
        }
        float gap = (alt - hz) / hz;
        float slope = (next - last) / hz;
        float trust = std::max(0.f, 1.f - mismatch / 0.18f);
        float w = 0.31f * trust / (1.f + 6000 * gap * gap + 900 * slope * slope);
        run = last_valid == t - 1 ? run + 1 : 1;
        last_valid = t;
        if (run >= 3) {
            f[t - 1] = proposal;
            if (c[t - 1] < .35f)
                c[t - 1] *= 1.f + support;
        }
        support = .32f *
                  std::max(0.f, 1.f - 14.f * mismatch - 650.f * slope * slope - 3200.f * gap * gap);
        proposal = std::clamp(hz + (alt - hz) * w, MinHz, MaxHz);
    }
}

}

#pragma once
#include "timing.h"
#include "weights.h"
#include <cmath>
#include <algorithm>

namespace astra::AF_TARGET {
inline bool steady_period(const float *x, int n, float &estimate) {

    float head = 0, tail = 0;
    for (int i = 0; i < 16; i++) {
        head += x[i] * x[i];
        tail += x[n - 1 - i] * x[n - 1 - i];
    }
    if (head < 1e-12f || tail < 1e-12f)
        return false;

    float low = 1e10f, high = 0, slow = 1e10f, fast = 0;
    for (int start = 0;; start += 1024) {
        int t = std::min(start, n - 1024);
        float e = 0, slope = 0;
#pragma omp simd reduction(+ : e, slope)
        for (int i = t; i < t + 1023; i++) {
            float delta = x[i + 1] - x[i];
            e += x[i] * x[i];
            slope += delta * delta;
        }
        if (e < 1e-10f)
            return false;
        low = std::min(low, e);
        high = std::max(high, e);
        slow = std::min(slow, slope / e);
        fast = std::max(fast, slope / e);
        if (high > low * 2.25f || fast > slow * 1.8f)
            return false;
        if (t == n - 1024)
            break;
    }
    constexpr int M = 1024;
    alignas(64) float d[M] = {};
    float power = 0;
    constexpr int prefix = 496;
    auto accumulate = [&](int first, int end) {
        unsigned state = 1;
        auto sample = [&] {
            state = state * 1664525u + 1013904223u;
            const float *p = x + (n == 1536 ? state & 511u : state % (n - M));
            if (!first)
                power += *p * *p;
            return p;
        };
        for (int j = 0; j < (n < 2048 ? 56 : 144); j += 4) {
            const float *p = sample(), *q = sample(), *r = sample(), *s = sample();
#pragma omp simd
            for (int k = first; k < end; k++) {
                float a = p[k] - *p, b = q[k] - *q;
                float c = r[k] - *r, e = s[k] - *s;
                d[k] = d[k] + a * a + b * b + c * c + e * e;
            }
        }
    };
    accumulate(0, prefix);
    bool extended = false;
    if (!(d[1] > 0 && d[1] < 4 * power))
        return false;
    for (int i = 2; i <= 490; i++) {
        if (d[i] > .60f * d[1] || d[i] >= d[i - 1] || d[i] > d[i + 1])
            continue;
        if (!extended) {
            accumulate(prefix, M);
            extended = true;
        }
        float period = i, best = power;
        int count = std::min(24, (M - 4) / (i + 1));
        for (int h = 1; h <= count; h++) {
            int k = int(period * h + .5f);
            if (k > 2 && k < M - 2) {
                if (d[k + 1] < d[k])
                    ++k;
                else if (d[k - 1] < d[k])
                    --k;
            }
            if (k <= 1 || k >= M - 1 || d[k] > .6f * d[1] || d[k] > d[k - 1] || d[k] > d[k + 1]) {
                best = power;
                break;
            }
            float left = d[k - 1] - d[k], right = d[k + 1] - d[k];
            float delta = .5f * (left - right) / (left + right + 1e-20f);
            period = (k + delta) / h;
            best = std::min(best, d[k]);
        }
        if (best > .02f * power)
            continue;
        bool fits = true;
        for (int h = 1; h <= std::min(count, 8); h++) {
            float exact = period * h;
            int k = int(exact + .5f);
            float offset = exact - k;
            if (k <= 0 || k >= M || d[k] > (.08f + 3.2f * offset * offset) * d[1]) {
                fits = false;
                break;
            }
        }
        if (!fits)
            continue;
        for (int k = 2; k < i - 1; k++)
            if (d[k] < std::max(.06f * power, .22f * d[1]) && d[k] < d[k - 1] && d[k] <= d[k + 1])
                return false;
        float hz = sample_rate / period;
        if (hz < MinHz * .999f || hz > MaxHz * 1.001f)
            return false;
        estimate = std::clamp(hz, MinHz, MaxHz);
        return true;
    }
    return false;
}

inline int note_boundary(const float *x, int n, int a, int b, float left, float right) {
    float u = sample_rate / left, v = sample_rate / right;
    int l = int(u), r = int(v);
    u -= l;
    v -= r;
    int split = (a + b + 1) / 2;
    float best = 0, cost = 0;
    for (int i = a + 1; i < b; i++) {
        float prev = 0, next = 0;
        for (int j = std::max(l + 1, i * hop_length - 48);
             j < std::min(n - r - 1, i * hop_length + 80); j += 4) {
            float p = x[j] - x[j - l] - u * (x[j - l - 1] - x[j - l]);
            float q = x[j] - x[j + r] - v * (x[j + r + 1] - x[j + r]);
            prev += p * p;
            next += q * q;
        }
        cost += (prev - next) / (prev + next + 1.e-22f);
        if (cost < best) {
            best = cost;
            split = i + 1;
        }
    }
    return split;
}

inline bool stationary(const float *x, int n, float *pitch, float *conf) {
    if (n < 3072)
        return false;
    int frames = frame_count(n);
    float hz;
    if (steady_period(x, n, hz)) {
        std::fill_n(pitch, frames, hz);
    } else {
        constexpr int width = 1536, hop = 4;
        auto probe = [&](int j, float &out) {
            int a = std::clamp(j * hop_length - width / 2, 0, n - width);
            return steady_period(x + a, width, out);
        };
        int prev = 0;
        if (!probe(0, hz)) {
            prev = 2 * hop;
            if (!probe(prev, hz))
                return false;
        }
        std::fill_n(pitch, prev + 1, hz);
        int supported = 1, matches = 0;
        for (int i = prev + hop; i < frames; i += hop) {
            if (i - prev > hop * 4)
                return false;
            if (!probe(i, hz))
                continue;
            if (std::abs(pitch[prev] - hz) < .0005f * hz)
                matches++;
            int mid = (prev + i + 1) / 2;
            if (std::abs(pitch[prev] - hz) > .01f * hz)
                mid = note_boundary(x, n, prev, i, pitch[prev], hz);
            for (int j = prev + 1; j < mid; j++)
                pitch[j] = pitch[prev];
            std::fill(pitch + mid, pitch + i + 1, hz);
            prev = i;
            supported++;
        }
        if (frames - prev > hop * 3 || supported * hop * 3 < 2 * frames ||
            matches * 5 < 3 * supported)
            return false;
        std::fill(pitch + prev + 1, pitch + frames, pitch[prev]);
    }
    std::fill_n(conf, frames, .999f);
    return true;
}

}

#pragma once
#include "spectrum.h"

namespace astra::AF_TARGET {
#if defined(AF_WIDE)
template <bool Center>
[[gnu::noinline]] static void moments(const float *x, int n, float *inv, float *mean = nullptr) {
    for (int i = 0; i < n; i += 16) {
        alignas(64) __m512 a[16] = {}, b[16] = {};
        int rows = std::min(n - i, 16);
        for (int r = 0; r < rows; r++) {
            auto p = x + (i + r) * D;
            auto squares = _mm512_setzero_ps(), total = squares;
            for (int j = 0; j < D; j += 16) {
                auto v = _mm512_loadu_ps(p + j);
                squares = _mm512_fmadd_ps(v, v, squares);
                if constexpr (Center)
                    total += v;
            }
            a[r] = squares;
            if constexpr (Center)
                b[r] = total;
        }
        auto sum = [](__m512(&v)[16]) {
            FFT::transpose(v);
            __m512 t = v[0];
#pragma GCC unroll 16
            for (int k = 1; k < 16; k++)
                t += v[k];
            return t;
        };
        auto variance = sum(a) / float(D);
        if constexpr (Center) {
            auto avg = sum(b) / float(D);
            _mm512_storeu_ps(mean + i, avg);
            variance = _mm512_max_ps(variance - avg * avg, _mm512_setzero_ps());
        }
        _mm512_storeu_ps(inv + i, 1.f / _mm512_sqrt_ps(variance + (Center ? 1e-5f : 1.192093e-7f)));
    }
}
#endif
inline void normalize(const Norm &norm, float *__restrict x, int n) {
    auto gamma = norm.gamma, beta = norm.beta;
#if defined(AF_WIDE)
    for (int i = 0; i < n; i += 32) {
        alignas(64) float means[32], inv[32];
        int count = std::min(n - i, 32);
        moments<true>(x + i * D, count, inv, means);
        for (int k = 0; k < count; k++) {
            float *p = x + (i + k) * D;
            for (int j = 0; j < D; j++)
                p[j] = (p[j] - means[k]) * (inv[k] * gamma[j]) + beta[j];
        }
    }
#else
    for (int i = 0; i < n; i++, x += D) {
        float a = 0, b = 0;
#pragma omp simd reduction(+ : a, b)
        for (int j = 0; j < D; j++) {
            a += x[j];
            b += x[j] * x[j];
        }
        a /= D;
        float inv = 1 / std::sqrt(std::max(0.f, b / D - a * a) + 1e-5f);
        for (int j = 0; j < D; j++)
            x[j] = (x[j] - a) * (inv * gamma[j]) + beta[j];
    }
#endif
}

inline void inverse_rms(const float *x, int rows, float *inv) {
#if defined(AF_WIDE)
    static_assert(Batch % 16 == 0);
    moments<false>(x, rows, inv);
#else
    for (int i = 0; i < rows; i++) {
        const float *p = x + i * D;
        float power = 0;
#pragma omp simd reduction(+ : power)
        for (int j = 0; j < D; j++)
            power += p[j] * p[j];
        inv[i] = power / D + 1.192093e-7f;
    }
#pragma omp simd
    for (int j = 0; j < rows; j++)
        inv[j] = 1 / std::sqrt(inv[j]);
#endif
}

}

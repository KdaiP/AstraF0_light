#pragma once
#include "activation.h"

namespace astra::AF_TARGET {
struct Peak {
    int k;
    float top, off, sum, prob;
};

inline Peak find_peak(const float *p) {
    int k = 0;
#if defined(AF_WIDE)
    __m512 best = _mm512_set1_ps(p[0]);
    int j = 0;
    __m512 best2 = best, best3 = best, best4 = best;
    for (; j + 64 <= N; j += 64) {
        best = _mm512_max_ps(best, _mm512_loadu_ps(p + j));
        best2 = _mm512_max_ps(best2, _mm512_loadu_ps(p + j + 16));
        best3 = _mm512_max_ps(best3, _mm512_loadu_ps(p + j + 32));
        best4 = _mm512_max_ps(best4, _mm512_loadu_ps(p + j + 48));
    }
    best = _mm512_max_ps(_mm512_max_ps(best, best2), _mm512_max_ps(best3, best4));
    for (; j + 16 <= N; j += 16)
        best = _mm512_max_ps(best, _mm512_loadu_ps(p + j));
    int remain = N - j;
    if (remain)
        best = _mm512_max_ps(best, _mm512_mask_loadu_ps(best, (1u << remain) - 1, p + j));
    const float top = _mm512_reduce_max_ps(best);
    const __m512 peak = _mm512_set1_ps(top);
    for (; k + 16 <= N; k += 16) {
        auto mask = _mm512_cmp_ps_mask(peak, _mm512_loadu_ps(p + k), _CMP_EQ_OQ);
        if (mask) {
            k += __builtin_ctz(mask);
            break;
        }
    }
#elif defined(AF_VECTOR_OPS)
    static_assert(N % 32 == 8);
    __m256 best[4];
    for (int i = 0; i < 4; ++i)
        best[i] = _mm256_loadu_ps(p + i * 8);
    for (int j = 32; j + 32 <= N; j += 32)
        for (int i = 0; i < 4; ++i)
            best[i] = _mm256_max_ps(best[i], _mm256_loadu_ps(p + j + i * 8));
    auto v = _mm256_max_ps(_mm256_max_ps(best[0], best[1]), _mm256_max_ps(best[2], best[3]));
    const float top = max8(_mm256_max_ps(v, _mm256_loadu_ps(p + N - 8)));
    for (; k + 8 <= N; k += 8) {
        auto equal = _mm256_cmp_ps(_mm256_set1_ps(top), _mm256_loadu_ps(p + k), _CMP_EQ_OQ);
        unsigned mask = _mm256_movemask_ps(equal);
        if (mask) {
            k += __builtin_ctz(mask);
            break;
        }
    }
#elif defined(AF_SIMD4)
    static_assert(N % 8 == 0);
    Float4 best[4] = {load4(p), load4(p + 4), load4(p + 8), load4(p + 12)};
#if defined(__SSE2__) || defined(_M_X64)
    auto higher = [](Float4 a, Float4 b) { return _mm_max_ps(a, b); };
#else
    auto higher = [](Float4 a, Float4 b) { return vmaxq_f32(a, b); };
#endif
    int i = 16;
    for (; i + 16 <= N; i += 16)
        for (int r = 0; r < 4; r++)
            best[r] = higher(best[r], load4(p + i + 4 * r));
    auto v = higher(higher(best[0], best[1]), higher(best[2], best[3]));
    for (; i < N; i += 4)
        v = higher(v, load4(p + i));
#if defined(__SSE2__) || defined(_M_X64)
    v = higher(v, _mm_movehl_ps(v, v));
    const float top = _mm_cvtss_f32(higher(v, _mm_shuffle_ps(v, v, 0x55)));
#else
    const float top = vmaxvq_f32(v);
#endif
    for (; k + 8 < N; k += 8) {
        auto high = higher(load4(p + k), load4(p + k + 4));
#if defined(__SSE2__) || defined(_M_X64)
        if (_mm_movemask_ps(_mm_cmpeq_ps(high, splat4(top))))
            break;
#else
        if (vmaxvq_u32(vceqq_f32(high, splat4(top))))
            break;
#endif
    }
#else
    float top = p[k];
#pragma omp simd reduction(max : top)
    for (int j = 0; j < N; j++)
        top = std::max(top, p[j]);
#endif
    while (k + 1 < N && p[k] < top)
        k++;
    float off = 0, sum = 1e-16f;
#if defined(AF_VECTOR_OPS)
    int lower = std::max(0, k - 4), upper = std::min(N, k + 5);
    int count = upper - lower;
    alignas(64) float weights[16];
#ifdef AF_WIDE
    __m512 logits = _mm512_maskz_loadu_ps((1u << (upper - lower)) - 1, p + lower);
    __m512 y = _mm512_max_ps(_mm512_set1_ps(-123.f), logits * (-1.44269504f));
    y = _mm512_min_ps(_mm512_set1_ps(123.f), y) + 127.f;
    __m512i idx = _mm512_cvttps_epi32(y);
    __m512 u = (y - _mm512_cvtepi32_ps(idx)) * .69314718f;
    __m512 gain = _mm512_castsi512_ps(_mm512_slli_epi32(idx, 23));
    __m512 v = 1.f + u * (1.f + u * (.5f + u * (.16666667f + u * (.04166667f + u * .008333333f))));
    _mm512_store_ps(weights, 1.f / (1.f + gain * v));
#else
    int i = 0;
    if (count >= 8) {
        _mm256_store_ps(weights, gate256(_mm256_loadu_ps(p + lower)));
        i = 8;
    }
    for (; i < count; i++)
        weights[i] = sigmoid(p[lower + i]);
#endif
    if (count == 9) {
#pragma GCC unroll 9
        for (int j = 0; j < 9; j++) {
            off = std::fma(weights[j], float(j - 4), off);
            sum += weights[j];
        }
    } else {
        for (int j = lower; j < upper; j++) {
            float weight = weights[j - lower];
            off = std::fma(weight, float(j - k), off);
            sum += weight;
        }
    }
    float prob = weights[k - lower];
#else
    for (int j = std::max(0, k - 4); j < std::min(N, k + 5); j++) {
        float weight = sigmoid(p[j]);
        off += weight * (j - k);
        sum += weight;
    }
    float prob = sigmoid(p[k]);
#endif
    return {k, top, off, sum, prob};
}

[[gnu::noinline]] static float rival_peak(const float *p, int k, float top, const float *hz,
                                          float *gap) {
    float alt = -2.f;
#if defined(AF_WIDE)
    __m512 best = _mm512_set1_ps(alt);
    for (int side = 0; side < 2; ++side) {
        int j = side ? k + 7 : 0, end = side ? N : k - 6;
        for (; j + 16 <= end; j += 16)
            best = _mm512_max_ps(best, _mm512_loadu_ps(p + j));
        if (j < end)
            best = _mm512_max_ps(best, _mm512_mask_loadu_ps(best, (1u << (end - j)) - 1, p + j));
    }
    alt = _mm512_reduce_max_ps(best);
#else
#pragma omp simd reduction(max : alt)
    for (int j = 0; j < k - 6; ++j)
        alt = std::max(alt, p[j]);
#pragma omp simd reduction(max : alt)
    for (int j = k + 7; j < N; ++j)
        alt = std::max(alt, p[j]);
#endif
    if (alt <= -2.f)
        return 0.f;
    int b = 0;
#if defined(AF_WIDE)
    for (; b + 16 <= N; b += 16) {
        auto mask = _mm512_cmp_ps_mask(_mm512_set1_ps(alt), _mm512_loadu_ps(p + b), _CMP_EQ_OQ);
        if (mask) {
            b += __builtin_ctz(mask);
            break;
        }
    }
#endif
    while (b < N && (std::abs(k - b) < 7 || p[b] != alt))
        ++b;
    if (b == N || std::abs(std::abs(k - b) - 61) <= 5)
        return 0.f;
    float sum = 0, off = 0;
    for (int j = std::max(0, b - 4); j < std::min(N, b + 5); ++j) {
        float w = sigmoid(p[j]);
        off += (j - b) * w;
        sum += w;
    }
    if (sum > 3.55f * sigmoid(alt))
        return 0.f;
    *gap = top - alt;
    return std::clamp(hz[b] * std::exp2(.01648f * off / sum), MinHz, MaxHz);
}

[[gnu::noinline]] static float recurrence(const float *x, int n, int i, float frequency) {
    constexpr int window = 384;
    int lag = int(float(sample_rate) / frequency + .5f);
    if (n < lag + window)
        return 0.f;
    const float *p = x + std::clamp(i * hop_length - (lag + window) / 2, 0, n - lag - window);
    int half = (lag + 1) / 2;
#if defined(AF_WIDE)
    __m512 energy = _mm512_setzero_ps(), cov = energy;
    for (int j = 0; j < window; j += 16) {
        __m512 l = _mm512_loadu_ps(p + j), r = _mm512_loadu_ps(p + j + lag);
        __m512 h = _mm512_loadu_ps(p + j + half);
        energy += l * l + r * r;
        cov += l * r - .2f * (l + r) * h;
    }
    float sum = _mm512_reduce_add_ps(energy), cross = _mm512_reduce_add_ps(cov);
#else
    float sum = 0, cross = 0;
#pragma omp simd reduction(+ : sum, cross)
    for (int j = 0; j < window; ++j) {
        float l = p[j], r = p[j + lag], h = p[j + half];
        sum += l * l + r * r;
        cross += l * r - .2f * (l + r) * h;
    }
#endif
    return 2.f * cross / (sum + 1.e-20f);
}

static inline float support_gap(const float *hz, const float *raw, int m, int i, float b) {
    float a = hz[i];
#if defined(__SSE2__)
    __m128 f = _mm_setr_ps(a, b, a, b), z = _mm_setzero_ps();
    __m128 slope = _mm_setr_ps(450.f, 450.f, 27.f, 27.f);
    __m128 weight = _mm_setr_ps(.36f, .36f, .10f, .10f);
    for (int j = std::max(i % 4, i - 100); j <= std::min(i + 100, m - 1); j += 4) {
        if (j == i)
            continue;
        __m128 v = _mm_set1_ps(hz[j]);
        __m128 d = (v - f) * (v - f) / (v * f);
        __m128 w = weight / (_mm_set1_ps(1.f) + slope * d);
        z += _mm_set1_ps(raw[j]) * (w + _mm_movehl_ps(w, w));
    }
    return _mm_cvtss_f32(_mm_shuffle_ps(z, z, 1)) - _mm_cvtss_f32(z);
#else
    auto support = [&](float f) {
        float z = 0;
        for (int j = std::max(i % 4, i - 100); j <= std::min(i + 100, m - 1); j += 4) {
            if (j == i)
                continue;
            float d = (hz[j] - f) * (hz[j] - f) / (hz[j] * f);
            z += raw[j] * (.36f / (1.f + 450.f * d) + .10f / (1.f + 27.f * d));
        }
        return z;
    };
    return support(b) - support(a);
#endif
}

}

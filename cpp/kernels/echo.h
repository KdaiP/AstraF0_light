#pragma once
#include "common.h"
#include "group_sums.h"
#include "parallel.h"
namespace astra::AF_TARGET {
using std::max;
using std::min;
constexpr float eps = 1e-16f;
inline float sq(float x) {
    return x * x;
}

inline int transient_peak(const float *x, float *filtered, float &total) {
    constexpr float g[] = {1.000000000f, -0.925741266f, 0.734443672f, -0.499351789f,
                           0.290960459f, -0.145291626f, 0.062176524f, -0.022802977f,
                           0.007166975f, -0.001930454f, 0.000445618f, -0.000088154f,
                           0.000014945f};
    constexpr int block = 256;
#if defined(AF_WIDE)
    __m512 sum = _mm512_setzero_ps(), high = sum;
    for (int j = 0; j < block; j += 16) {
        __m512 v = _mm512_loadu_ps(x + j);
#pragma GCC unroll 4
        for (int i = 1; i <= 12; i++)
            v += _mm512_set1_ps(g[i]) * (_mm512_loadu_ps(x + j - i) + _mm512_loadu_ps(x + j + i));
        _mm512_storeu_ps(filtered + j, v);
        sum += v * v;
        high = _mm512_max_ps(high, _mm512_abs_ps(v));
    }
    total += _mm512_reduce_add_ps(sum);
    float maxamp = _mm512_reduce_max_ps(high);
    int k = 0;
    for (; k < block; k += 16) {
        auto mask = _mm512_cmp_ps_mask(_mm512_abs_ps(_mm512_loadu_ps(filtered + k)),
                                       _mm512_set1_ps(maxamp), _CMP_EQ_OQ);
        if (mask) {
            k += __builtin_ctz(mask);
            break;
        }
    }
    if (k == block)
        return -1;
#else
#ifdef AF_VECTOR_OPS
    for (int j = 0; j < block; j += 8) {
        __m256 v = _mm256_loadu_ps(x + j);
        for (int i = 1; i <= 12; i++)
            v += _mm256_set1_ps(g[i]) * (_mm256_loadu_ps(x + j - i) + _mm256_loadu_ps(x + j + i));
        _mm256_storeu_ps(filtered + j, v);
    }
#else
    std::copy_n(x, block, filtered);
    for (int i = 1; i <= 12; i++)
        for (int j = 0; j < block; j++)
            filtered[j] += g[i] * (x[j - i] + x[j + i]);
#endif
    float maxamp = 0;
#pragma omp simd reduction(max : maxamp)
    for (int j = 0; j < block; j++)
        maxamp = max(maxamp, std::abs(filtered[j]));
    for (int j = 0; j < block; j++)
        total += sq(filtered[j]);
    int k = 0;
    while (k + 1 < block && std::abs(filtered[k]) != maxamp)
        ++k;
#endif
    return k;
}

[[gnu::noinline]] inline float correlate(const float *__restrict diff, int length, int stride,
                                         float *__restrict val, int first, int last) {
    float energy = 0;
    int j = 1;
#if defined(AF_VECTOR_OPS) || defined(AF_SIMD4)
    for (; j + 3 * stride <= length; j += 4 * stride) {
        float a = diff[j], b = diff[j + stride], c = diff[j + 2 * stride], d = diff[j + 3 * stride];
        energy += a * a;
        energy += b * b;
        energy += c * c;
        energy += d * d;
#if defined(AF_WIDE)
        for (int k = first; k < last; k += 16) {
            __m512 v = _mm512_loadu_ps(val + k);
            v += _mm512_set1_ps(a) * _mm512_loadu_ps(diff + j + k);
            v += _mm512_set1_ps(b) * _mm512_loadu_ps(diff + j + k + stride);
            v += _mm512_set1_ps(c) * _mm512_loadu_ps(diff + j + k + 2 * stride);
            v += _mm512_set1_ps(d) * _mm512_loadu_ps(diff + j + k + 3 * stride);
            _mm512_storeu_ps(val + k, v);
        }
#elif defined(AF_SIMD4)
        for (int k = first; k < last; k += 4) {
            auto v = load4(val + k);
            v = mac4(splat4(a), load4(diff + j + k), v);
            v = mac4(splat4(b), load4(diff + j + k + stride), v);
            v = mac4(splat4(c), load4(diff + j + k + 2 * stride), v);
            v = mac4(splat4(d), load4(diff + j + k + 3 * stride), v);
            store4(val + k, v);
        }
#else
        for (int k = first; k < last; k += 8) {
            __m256 v = _mm256_loadu_ps(val + k);
            v += _mm256_set1_ps(a) * _mm256_loadu_ps(diff + j + k);
            v += _mm256_set1_ps(b) * _mm256_loadu_ps(diff + j + k + stride);
            v += _mm256_set1_ps(c) * _mm256_loadu_ps(diff + j + k + 2 * stride);
            v += _mm256_set1_ps(d) * _mm256_loadu_ps(diff + j + k + 3 * stride);
            _mm256_storeu_ps(val + k, v);
        }
#endif
    }
#endif
    for (; j <= length; j += stride) {
        float v = diff[j];
        energy += v * v;
        for (int d = first; d < last; d++)
            val[d] += v * diff[j + d];
    }
    return energy;
}

inline float sparse_lags(const float *p, int length, int end, float *val, Team &team) {
    constexpr int rate = 8, start = 96;
    alignas(64) float diff[6144 + 15];
    team.ranges(length, 128, [&](int first, int stop, int) {
#if defined(AF_WIDE)
        __m512 last = _mm512_setzero_ps(), prev_diff = last;
        auto previous = [](__m512 x, __m512 prev) {
            return _mm512_castsi512_ps(
                _mm512_alignr_epi32(_mm512_castps_si512(x), _mm512_castps_si512(prev), 15));
        };
        if (first) {
            last = sum_groups8(p + (first - 16) * rate);
            prev_diff = last - previous(last, _mm512_setzero_ps());
        }
        for (int j = first; j < stop; j += 16) {
            __m512 sum = sum_groups8(p + j * rate);
            __m512 delta = sum - previous(sum, last);
            __m512 y = delta - .70f * previous(delta, prev_diff);
            last = sum;
            prev_diff = delta;
            alignas(64) float square[16];
            _mm512_store_ps(square, y * y);
            float v = eps;
            for (float z : square)
                v += z;
            _mm512_store_ps(diff + j, y * (1.f / _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(v)))));
        }
#else
    auto group = [&](int j) {
        float y = 0;
        for (int i = 0; i < rate; i++)
            y += p[j * rate + i];
        return y;
    };
    float prev = first ? group(first - 1) : 0;
    float delta = first ? prev - group(first - 2) : 0;
    for (int j = first; j < stop; j++) {
        float y = group(j);
        diff[j] = y - prev;
        prev = y;
    }
    for (int j = stop - 1; j > first; j--)
        diff[j] -= .70f * diff[j - 1];
    if (first)
        diff[first] -= .70f * delta;
    for (int j = first; j < stop; j += 16) {
        float v = eps;
        for (int k = j; k < j + 16; k++)
            v += sq(diff[k]);
        float scale = 1 / std::sqrt(v);
        for (int k = j; k < j + 16; k++)
            diff[k] *= scale;
    }
#endif
    });
    int stride = max(1, (length - end) / 510);
    std::fill_n(diff + length, 15, 0.f);
    float total = 0;
    team.ranges(end - start, 16, [&](int first, int last, int) {
        float energy = correlate(diff, length - end, stride, val, start + first, start + last);
        if (!first)
            total = energy;
    });
    return total;
}

inline int refine_lag(const float *p, int length, int lag) {
    constexpr int rate = 8;
    int offset = 0;
    float best = eps;
    alignas(64) float scores[16] = {};
    const int base = lag * rate - 7;
    int i = 1;
    for (; i + base + 15 < length * rate; i += 13) {
        const float d = p[i] - p[i - 1];
        const float *q = p + i + base;
#pragma omp simd
        for (int j = 0; j < 16; ++j)
            scores[j] += d * (q[j] - q[j - 1]);
    }
    for (int j = 0; j < 15; j++) {
        int d = base + j;
        for (int t = i; t + d < length * rate; t += 13)
            scores[j] += (p[t] - p[t - 1]) * (p[t + d] - p[t + d - 1]);
        if (scores[j] > best)
            best = scores[j], offset = d;
    }
    return offset;
}

struct EchoMatch {
    float xx, xy, yy;
};

[[gnu::noinline]] inline EchoMatch echo_match(const float *x, int offset, int block, int j) {
    float xx = eps, xy = 0, yy = eps;
#pragma omp simd reduction(+ : xx, xy, yy)
    for (int i = 1 + j * block; i <= block * (j + 1); i += 4) {
        float a = x[i] - x[i - 1], b = x[i + offset] - x[i + offset - 1];
        xx += a * a;
        yy += b * b;
        xy += a * b;
    }
    return {xx, xy, yy};
}
}

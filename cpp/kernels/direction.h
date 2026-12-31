#pragma once
#include "spectrum.h"
#include "group_sums.h"
#include "model/auxiliary.h"

namespace astra::AF_TARGET {
struct Direction : DirectionWeights {
    [[gnu::noinline]] static void layer(const float *__restrict in, float *__restrict out, int n,
                                        const float *b, int k, const float *__restrict w) {
        int t = 0;
#if defined(AF_WIDE)
        for (; t + 8 <= n; t += 8) {
            __m512 v[8];
#pragma GCC unroll 8
            for (auto &a : v)
                a = _mm512_loadu_ps(b);
            for (int i = 0; i < k; i++) {
                auto coef = _mm512_loadu_ps(w + 16 * i);
                auto row = in + t * 16 + i - k / 2 + 8;
#pragma GCC unroll 8
                for (int r = 0; r < 8; r++)
                    v[r] += coef * _mm512_set1_ps(row[r * 16]);
            }
#pragma GCC unroll 8
            for (int r = 0; r < 8; r++)
                _mm512_storeu_ps(out + (t + r) * 16, _mm512_max_ps(_mm512_setzero_ps(), v[r]));
        }
#elif defined(__AVX2__)
        for (; t + 4 <= n; t += 4) {
            __m256 lo[4], hi[4];
            for (int r = 0; r < 4; r++) {
                lo[r] = _mm256_loadu_ps(b);
                hi[r] = _mm256_loadu_ps(b + 8);
            }
            for (int i = 0; i < k; i++) {
                auto left = _mm256_loadu_ps(w + 16 * i);
                auto right = _mm256_loadu_ps(w + 16 * i + 8);
                auto row = in + t * 16 + i - k / 2 + 8;
#pragma GCC unroll 4
                for (int r = 0; r < 4; r++) {
                    auto x = _mm256_set1_ps(row[r * 16]);
                    lo[r] = _mm256_fmadd_ps(x, left, lo[r]);
                    hi[r] = _mm256_fmadd_ps(x, right, hi[r]);
                }
            }
            for (int r = 0; r < 4; r++) {
                _mm256_storeu_ps(out + (t + r) * 16, _mm256_max_ps(_mm256_setzero_ps(), lo[r]));
                _mm256_storeu_ps(out + (t + r) * 16 + 8, _mm256_max_ps(_mm256_setzero_ps(), hi[r]));
            }
        }
#elif defined(AF_SIMD4)
#if defined(__aarch64__) || defined(_M_ARM64)
        constexpr int rows = 4;
#else
        constexpr int rows = 2;
#endif
        for (; t + rows <= n; t += rows) {
            Float4 sum[rows][4];
            for (auto &row : sum)
                for (int j = 0; j < 4; ++j)
                    row[j] = load4(b + j * 4);
            for (int i = 0; i < k; ++i) {
                auto row = in + t * 16 + i - k / 2 + 8;
#pragma GCC unroll 4
                for (int r = 0; r < rows; ++r) {
                    auto x = splat4(row[r * 16]);
#pragma GCC unroll 4
                    for (int j = 0; j < 4; ++j)
                        sum[r][j] = mac4(x, load4(w + 16 * i + j * 4), sum[r][j]);
                }
            }
            for (int r = 0; r < rows; ++r)
                for (int j = 0; j < 4; ++j) {
                    auto v = sum[r][j];
#if defined(__SSE2__) || defined(_M_X64)
                    v = _mm_max_ps(v, splat4(0.f));
#else
                    v = vmaxq_f32(v, splat4(0.f));
#endif
                    store4(out + (t + r) * 16 + 4 * j, v);
                }
        }
#endif
        for (; t < n; t++) {
            float sums[16];
            std::copy_n(b, 16, sums);
            for (int i = 0; i < k; i++) {
                float f = in[t * 16 + i - k / 2 + 8];
#pragma omp simd
                for (int j = 0; j < 16; j++)
                    sums[j] += w[i * 16 + j] * f;
            }
            for (int j = 0; j < 16; j++)
                out[t * 16 + j] = std::max(sums[j], 0.f);
        }
    }
#if defined(AF_AMX)
    [[gnu::noinline]] static void fast_layer(const float *in, float *out, int n,
                                             const signed char *weight, const float *scale,
                                             const float *b, int width) {
        alignas(64) __m512i w[48];
        const auto pairs =
            _mm512_set_epi16(31, 15, 30, 14, 29, 13, 28, 12, 27, 11, 26, 10, 25, 9, 24, 8, 23, 7,
                             22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
        auto read = [](const signed char *p) {
            auto q = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
            return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q));
        };
        for (int i = 0; i < width; i += 2) {
            auto p = weight + 16 * i;
            auto v = _mm512_cvtne2ps_pbh(read(p + 16), read(p));
            w[i / 2] = _mm512_permutexvar_epi16(pairs, reinterpret_cast<__m512i>(v));
        }
        std::memset(w + width / 2, 0, 8 * sizeof(*w));

        alignas(64) __m256bh buf[frames + 5];
        int padded = (n + 15) & ~15;
        std::memset(buf, 0, 2 * sizeof(*buf));
        for (int i = 0; i < n; ++i)
            buf[i + 2] = _mm512_cvtneps_pbh(_mm512_loadu_ps(in + 16 * i));
        std::memset(buf + n + 2, 0, sizeof(*buf) * (padded + 3 - n));
        __asm__ volatile("" ::: "memory");
        _tile_loadd(1, w, 64);
        _tile_loadd(2, w + 16, 64);
        if (width == 80)
            _tile_loadd(3, w + 32, 64);
        for (int i = 0; i < n; i += 16) {
            const auto *src = buf + i + (width == 80 ? 0 : 1);
            _tile_zero(0);
            _tile_loadd(4, src, 32);
            _tile_loadd(5, src + 2, 32);
            _tile_dpbf16ps(0, 4, 1);
            _tile_dpbf16ps(0, 5, 2);
            if (width == 80) {
                _tile_loadd(6, src + 4, 32);
                _tile_dpbf16ps(0, 6, 3);
            }
            _tile_stored(0, out + 16 * i, 64);
        }
        __asm__ volatile("" ::: "memory");
        auto s = _mm512_loadu_ps(scale), bias = _mm512_loadu_ps(b);
        for (int i = 0; i < n; ++i) {
            auto v = _mm512_loadu_ps(out + 16 * i);
            _mm512_storeu_ps(out + 16 * i,
                             _mm512_max_ps(_mm512_setzero_ps(), _mm512_fmadd_ps(v, s, bias)));
        }
    }
#endif
    static constexpr int frames = 400;
    static constexpr int buffer_size(int m) {
        int n = std::min(m, frames);
#ifdef AF_AMX
        n = (n + 15) & ~15;
#endif
        return (n + 4) * 16;
    }
#ifdef AF_AMX
    static constexpr int buffers = 3;
#else
    static constexpr int buffers = 2;
#endif
    static constexpr float threshold = 1.65f;

    float operator()(const float *x, int m, float *tmp, Team &team) const {
        int n = std::min(m, frames);
        const int span = buffer_size(m);
        float *a = tmp + 32, *b = a + span;
        std::fill_n(a - 32, 32, 0);
        std::fill_n(b - 32, 32, 0);
        std::fill_n(a + 16 * n, 32, 0);
        std::fill_n(b + 16 * n, 32, 0);
        const int base = (m - n) / 2;
        team.ranges(m, FFT::B, [&](int first, int end, int) {
            for (int i = std::max(first, base); i < std::min(end, base + n); ++i) {
                auto row = a + (i - base) * 16;
                const float *p = x + i * 128;
#if defined(AF_WIDE)
                _mm512_storeu_ps(row, sum_groups8(p) * .125f);
#else
                for (int j = 0; j < 16; j++) {
                    float s = 0;
#pragma GCC unroll 8
                    for (int r = 0; r < 8; r++)
                        s += p[j * 8 + r];
                    row[j] = s * .125f;
                }
#endif
            }
        });
        float mean[16] = {};
        for (int t = 0; t < n; ++t)
            for (int j = 0; j < 16; ++j)
                mean[j] += a[t * 16 + j];
        for (float &z : mean)
            z /= n;
        for (int t = 0; t < n; t++)
            for (int j = 0; j < 16; j++)
                a[t * 16 + j] -= mean[j];
#if defined(AF_AMX)
        {
            auto d = tmp + 2 * span;
            fast_layer(a, b, n, weights0, scale0, bias0, 80);
            fast_layer(b, d, n, weights1, scale1, bias1, 80);
            fast_layer(d, b, n, weights2, scale2, bias2, 48);
            auto sums = _mm512_setzero_ps();
            for (int i = 0; i < n; i++)
                sums += _mm512_loadu_ps(b + 16 * i);
            auto out = _mm512_reduce_add_ps(_mm512_loadu_ps(weights3) * sums) / n + bias3[0];
            if (std::abs(out - threshold) > .20f)
                return out;
            std::fill_n(b + 16 * n, 32, 0);
        }
#endif
        const auto &filters = expanded();
        auto run = [&](const float *in, float *out, const float *w, const float *bias, int k) {
            team.ranges(n, 8, [&](int first, int end, int) {
                layer(in + 16 * first, out + 16 * first, end - first, bias, k, w);
            });
        };
        run(a, b, filters.first, bias0, 80);
        run(b, a, filters.second, bias1, 80);
        run(a, b, filters.last, bias2, 48);
        float sums[16] = {}, out = 0;
        for (int t = 0; t < n; t++)
            for (int j = 0; j < 16; j++)
                sums[j] += b[t * 16 + j];
        for (int j = 0; j < 16; j++)
            out += weights3[j] * sums[j];
        return out / n + bias3[0];
    }
};
}

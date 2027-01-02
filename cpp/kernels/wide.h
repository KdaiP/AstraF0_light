#pragma once
#include "activation.h"

namespace astra::AF_TARGET {
#ifdef AF_AMX
constexpr int Rows = 16;
#elif defined(AF_AVX512BW)
constexpr int Rows = 4;
#else
constexpr int Rows = 8;
#endif

template <int K>
[[gnu::noinline]] inline void quantize_rows(const float *x, int n, int32_t *q, float *steps,
                                            int capacity) {
    constexpr int Stride = (K + 63) / 64 * 16;
    static_assert(K % 32 == 0);
    alignas(64) float inv[32];
    for (int r = 0; r < n; r++) {
        __m512 high = _mm512_setzero_ps(), high2 = _mm512_setzero_ps();
#pragma GCC unroll 5
        for (int i = 0; i < K; i += 32) {
            high = _mm512_max_ps(high, _mm512_abs_ps(_mm512_loadu_ps(x + r * K + i)));
            high2 = _mm512_max_ps(high2, _mm512_abs_ps(_mm512_loadu_ps(x + r * K + i + 16)));
        }
        high = _mm512_max_ps(high, high2);
        inv[r] = std::max(_mm512_reduce_max_ps(high), 1e-30f);
    }
    for (int i = 0; i < n; i += 16) {
        auto mask = __mmask16(n - i >= 16 ? 65535 : ((1u << (n - i)) - 1));
        auto span = _mm512_maskz_loadu_ps(mask, inv + i);
        _mm512_mask_storeu_ps(steps + i, mask, span * (1.f / 127));
        _mm512_store_ps(inv + i, _mm512_maskz_div_ps(mask, _mm512_set1_ps(127.f), span));
    }
    for (int r = 0; r < n; r++) {
        const __m512 a = _mm512_set1_ps(inv[r]);

        auto read = [&](int i) {
            if (i >= K)
                return _mm512_setzero_si512();
            return _mm512_cvtps_epi32(_mm512_loadu_ps(x + r * K + i) * a);
        };
        const auto order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        constexpr int packed = Stride * 4;
#pragma GCC unroll 3
        for (int i = 0; i < packed; i += 64) {
            auto lo = _mm512_packs_epi32(read(i), read(i + 16));
            auto hi = _mm512_packs_epi32(read(i + 32), read(i + 48));
            auto v = _mm512_packs_epi16(lo, hi);
            v = _mm512_permutexvar_epi32(order, v);
            _mm512_storeu_si512(q + r * Stride + i / 4, v);
        }
    }
    if (n < capacity)
        std::memset(q + n * Stride, 0, (capacity - n) * Stride * 4);
}

template <int R, bool gated>
[[gnu::noinline]] inline void vector_project(int K, const float *x, float *out, int rows, int N,
                                             const float *bias, const int8_t (*blocks)[16][4],
                                             const int32_t *correction, const float *scale,
                                             bool residual) {
    constexpr int step = gated ? 16 : 32, gap = gated ? D : 16;
    const int width = gated ? D : N;
    for (int i = 0; i < rows; i += R) {
        const int n = std::min(R, rows - i);
        constexpr int max_input = 512;
        alignas(64) int32_t q[R * (max_input / 4)];
        int stride = (K + 63) / 64 * 16;
        float steps[R];

        if (K == 160)
            quantize_rows<160>(x + i * 160, n, q, steps, R);
        else
            quantize_rows<512>(x + i * 512, n, q, steps, R);
        for (int j = 0; j < stride * R; ++j)
            q[j] ^= input_mask;
        for (int j = 0; j < width; j += step) {
            __m512i a[R], b[R];
#pragma GCC unroll 16
            for (int r = 0; r < R; r++) {
                a[r] = _mm512_load_si512(correction + j);
                b[r] = _mm512_load_si512(correction + j + gap);
            }
#ifdef AF_AVX512BW
            if constexpr (R == Rows) {
                auto w = blocks + j / 16 * (K / 4);
                const int delta = (gap / 16) * (K / 4);
                const auto order = K == D ? channel_pairs : stem_pairs;
#pragma GCC unroll 1
                for (int k = 0; k < K / 4; k += 2) {
                    int t = order[k], u = order[k + 1];
                    auto l0 = _mm512_load_si512(w + t), l1 = _mm512_load_si512(w + u);
                    auto r0 = _mm512_load_si512(w + t + delta);
                    auto r1 = _mm512_load_si512(w + u + delta);
#pragma GCC unroll 4
                    for (int r = 0; r < R; r++) {
                        auto x = _mm512_set1_epi32(q[r * stride + t]);
                        auto y = _mm512_set1_epi32(q[r * stride + u]);
                        auto dot = [&](__m512i v, __m512i z) {
                            auto sum = _mm512_add_epi16(_mm512_maddubs_epi16(x, v),
                                                        _mm512_maddubs_epi16(y, z));
                            return _mm512_madd_epi16(sum, _mm512_set1_epi16(1));
                        };
                        a[r] = _mm512_add_epi32(a[r], dot(l0, l1));
                        b[r] = _mm512_add_epi32(b[r], dot(r0, r1));
                    }
                }
            } else {
                for (int k = 0; k < K / 4; ++k) {
                    const auto *w = blocks + j / 16 * (K / 4) + k;
                    auto w0 = _mm512_load_si512(w),
                         w1 = _mm512_load_si512(w + (gap / 16) * (K / 4));
#pragma GCC unroll 4
                    for (int r = 0; r < R; r++) {
                        auto v = _mm512_set1_epi32(q[r * stride + k]);
                        auto lo = _mm512_maddubs_epi16(v, w0), hi = _mm512_maddubs_epi16(v, w1);
                        a[r] = _mm512_add_epi32(a[r], _mm512_madd_epi16(lo, _mm512_set1_epi16(1)));
                        b[r] = _mm512_add_epi32(b[r], _mm512_madd_epi16(hi, _mm512_set1_epi16(1)));
                    }
                }
            }
#else
#pragma GCC unroll 2
            for (int k = 0; k < K / 4; k++) {
                const auto *w = blocks + j / 16 * (K / 4) + k;
                __m512i w0 = _mm512_load_si512(w), w1 = _mm512_load_si512(w + (gap / 16) * (K / 4));
#pragma GCC unroll 16
                for (int r = 0; r < R; r++) {
                    __m512i v = _mm512_set1_epi32(q[r * stride + k]);
                    a[r] = _mm512_dpbusd_epi32(a[r], v, w0);
                    b[r] = _mm512_dpbusd_epi32(b[r], v, w1);
                }
            }
#endif
            __m512 s0 = _mm512_load_ps(scale + j), s1 = _mm512_load_ps(scale + j + gap);
            __m512 bias0 = _mm512_loadu_ps(bias + j);
            __m512 bias1 = _mm512_loadu_ps(bias + j + gap);
            for (int r = 0; r < n; r++) {
                float *y = out + (i + r) * width + j;
                __m512 v = _mm512_set1_ps(steps[r]);
                __m512 x0 = _mm512_cvtepi32_ps(a[r]);
                __m512 x1 = _mm512_cvtepi32_ps(b[r]);
                x0 = _mm512_fmadd_ps(x0, _mm512_mul_ps(v, s0), bias0);
                x1 = _mm512_fmadd_ps(x1, _mm512_mul_ps(v, s1), bias1);
                if (!gated && residual) {
                    x0 += _mm512_loadu_ps(y);
                    x1 += _mm512_loadu_ps(y + 16);
                }
                if constexpr (gated)
                    _mm512_storeu_ps(y, x0 * silu512(x1));
                else {
                    _mm512_storeu_ps(y, x0);
                    _mm512_storeu_ps(y + 16, x1);
                }
            }
        }
    }
}

template <int R, bool gated = false, int K, int C>
inline void vector_rows(const Dense<K, C> &w, const float *x, float *y, int n, bool residual) {
    static_assert(!gated || C == 2 * D);
    vector_project<R, gated>(K, x, y, n, C, w.bias, w.blocks, w.correction, w.scale, residual);
}

#ifdef AF_AMX
template <bool gated, int K, int C>
[[gnu::noinline]] inline void amx_project(const Dense<K, C> &w, const float *x, float *out, int n,
                                          bool residual = false) {
    if (n == 1)
        return vector_rows<1, gated>(w, x, out, n, residual);
    if (n == 2)
        return vector_rows<2, gated>(w, x, out, n, residual);
    constexpr int P = (K + 63) / 64 * 64;
    constexpr int strips = P / 64, batch = 32, chunk = 5;
    static_assert(2 * chunk * strips >= batch / 2);
    alignas(64) int32_t q[batch * (P / 4)], tile[32][32];
    float steps[batch];

    quantize_rows<K>(x, n, q, steps, n <= Rows ? Rows : batch);
    __asm__ volatile("" ::: "memory");
    constexpr int width = gated ? 16 : 32;
    constexpr int gap = gated ? C / 2 : 16;
    static_assert(K != D || strips == 3);
    const bool reuse = K == D && n <= Rows;
    if (reuse) {
        _tile_loadd(4, q, P);
        _tile_loadd(5, q + 16, P);
        _tile_loadd(6, q + 32, P);
    }
    for (int pair = 0; pair <= C / 32; ++pair) {
        const bool load = pair < C / 32;
        const int first = pair * (width / 16) * (K / 4);
        const int last = first + (gap / 16) * (K / 4);
        auto finish = [&](int start) __attribute__((always_inline)) {
            if (!pair || start >= n)
                return;
            const int left = (pair - 1) * width;
            const int right = left + gap;
            __m512 s0 = _mm512_load_ps(w.scale + left), s1 = _mm512_load_ps(w.scale + right);
            __m512 bias0 = _mm512_loadu_ps(w.bias + left);
            __m512 bias1 = _mm512_loadu_ps(w.bias + right);
            auto row = [&](int r) __attribute__((always_inline)) {
                float *y = out + r * (gated ? C / 2 : C) + left;
                __m512 v = _mm512_set1_ps(steps[r]);
                __m512 x0 = _mm512_cvtepi32_ps(_mm512_load_si512(tile[r]));
                __m512 x1 = _mm512_cvtepi32_ps(_mm512_load_si512(tile[r] + 16));
                x0 = _mm512_fmadd_ps(x0, _mm512_mul_ps(v, s0), bias0);
                x1 = _mm512_fmadd_ps(x1, _mm512_mul_ps(v, s1), bias1);
                if (!gated && residual) {
                    x0 += _mm512_loadu_ps(y);
                    x1 += _mm512_loadu_ps(y + 16);
                }
                if constexpr (gated)
                    _mm512_storeu_ps(y, x0 * silu512(x1));
                else {
                    _mm512_storeu_ps(y, x0);
                    _mm512_storeu_ps(y + 16, x1);
                }
            };
            if (gated && start + chunk <= n) {
#pragma GCC unroll 5
                for (int r = start; r < start + chunk; r++)
                    row(r);
            } else {
                const int end = std::min(n, start + chunk);
#pragma GCC unroll 1
                for (int r = start; r < end; r++)
                    row(r);
            }
        };
        if (load) {
            _tile_zero(0);
            _tile_zero(1);
            if (n > 16) {
                _tile_zero(2);
                _tile_zero(3);
            }
        }
        if (reuse) {
            if (load) {
                _tile_loadd(7, w.blocks[first], 64);
                _tile_dpbssd(0, 4, 7);
                _tile_loadd(2, w.blocks[last], 64);
                _tile_dpbssd(1, 4, 2);
            }
            finish(0);
            if (load) {
                _tile_loadd(7, w.blocks[first + 16], 64);
                _tile_dpbssd(0, 5, 7);
                _tile_loadd(2, w.blocks[last + 16], 64);
                _tile_dpbssd(1, 5, 2);
            }
            finish(chunk);
            if (load) {
                _tile_loadd(7, w.blocks[first + 32], 64);
                _tile_dpbssd(0, 6, 7);
                _tile_loadd(2, w.blocks[last + 32], 64);
                _tile_dpbssd(1, 6, 2);
            }
            finish(2 * chunk);
            finish(3 * chunk);
            static_assert(4 * chunk >= Rows);
        } else {
#pragma GCC unroll 1
            for (int k = 0; k < strips; k++) {
                if (load) {
                    _tile_loadd(4, q + k * 16, P);
                    _tile_loadd(5, w.blocks[first + k * 16], 64);
                }
                finish(k * 2 * chunk);
                if (load) {
                    _tile_loadd(6, w.blocks[last + k * 16], 64);
                    _tile_dpbssd(0, 4, 5);
                    _tile_dpbssd(1, 4, 6);
                    if (n > 16) {
                        _tile_loadd(7, q + 16 * (P / 4) + k * 16, P);
                        _tile_dpbssd(2, 7, 5);
                        _tile_dpbssd(3, 7, 6);
                    }
                }
                finish(k * 2 * chunk + chunk);
            }
        }
        if (load) {
            _tile_stored(0, tile[0], 128);
            _tile_stored(1, tile[0] + 16, 128);
        }
        for (int j = 2 * strips * chunk; j < batch; j += chunk)
            finish(j);
        if (load && n > 16) {
            _tile_stored(2, tile[16], 128);
            _tile_stored(3, tile[16] + 16, 128);
        }
    }
}
#endif

template <bool gated, int K, int C>
inline void wide_project(const Dense<K, C> &w, const float *x, float *y, int rows, bool residual) {
#ifdef AF_AMX
    amx_project<gated>(w, x, y, rows, residual);
#else
    int rem = rows % Rows;
    if (!rem || rem > Rows / 2)
        return vector_rows<Rows, gated>(w, x, y, rows, residual);
    int count = rows - rem;
    if (count)
        vector_rows<Rows, gated>(w, x, y, count, residual);
    x += count * K;
    y += count * (gated ? D : C);
    if (rem == 1)
        return vector_rows<1, gated>(w, x, y, rem, residual);
    vector_rows<Rows / 2, gated>(w, x, y, rem, residual);
#endif
}

template <bool residual = false, int K, int C>
inline void project(const Dense<K, C> &w, const float *x, float *y, int rows) {
    wide_project<false>(w, x, y, rows, residual);
}

}

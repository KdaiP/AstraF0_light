#pragma once
#include "common.h"
#include <cassert>

namespace astra::AF_TARGET {
#if (defined(__SSE2__) || defined(_M_X64)) && !defined(__AVX2__)
using Packed = __m128i;
#ifdef AF_SSSE3
constexpr int PackWidth = 4;
#else
constexpr int PackWidth = 2;
#endif
#else
using Packed = int32_t;
constexpr int PackWidth = 4;
#endif

#if defined(AF_AVXVNNI)
constexpr int Rows = 6;
template <int K, int R> inline void dot(const Packed *q, const Tile *w, int32_t *dst) {
    constexpr int stride = K / 4;
    __m256i a[R] = {}, b[R] = {};
#if defined(__GNUC__) && !defined(__clang__)
    if constexpr (R == 6) {
        const auto *end = q + stride;
#define AF_DOT(row, left, right)                                                                   \
    "vpbroadcastd " #row "*%c[step](%[q]), %%ymm14\n\t"                                            \
    "%{vex%} vpdpbusd %%ymm12, %%ymm14, %" #left "\n\t"                                            \
    "%{vex%} vpdpbusd %%ymm13, %%ymm14, %" #right "\n\t"
        __asm__ volatile(
            ".p2align 5\n\t"
            "1:\n\t"
            "vmovdqa (%[w]), %%ymm12\n\t"
            "vmovdqa 32(%[w]), %%ymm13\n\t"
            AF_DOT(0, 0, 6) AF_DOT(1, 1, 7) AF_DOT(2, 2, 8)
            AF_DOT(3, 3, 9) AF_DOT(4, 4, 10) AF_DOT(5, 5, 11)
            "add $64, %[w]\n\t"
            "add $4, %[q]\n\t"
            "cmp %[end], %[q]\n\t"
            "jb 1b"
            : "+&x"(a[0]), "+&x"(a[1]), "+&x"(a[2]), "+&x"(a[3]), "+&x"(a[4]), "+&x"(a[5]),
              "+&x"(b[0]), "+&x"(b[1]), "+&x"(b[2]), "+&x"(b[3]), "+&x"(b[4]), "+&x"(b[5]),
              [q] "+&r"(q), [w] "+&r"(w)
            : [step] "i"(K), [end] "r"(end)
            : "memory", "cc", "ymm12", "ymm13", "ymm14");
#undef AF_DOT
    } else
#endif
    {
#pragma GCC unroll 2
        for (int k = 0; k < stride; k++) {
            auto p = reinterpret_cast<const __m256i *>(w + k);
            auto left = _mm256_load_si256(p), right = _mm256_load_si256(p + 1);
#pragma GCC unroll 6
            for (int r = 0; r < R; r++) {
                auto v = _mm256_set1_epi32(q[r * stride + k]);
                a[r] = _mm256_dpbusd_avx_epi32(a[r], v, left);
                b[r] = _mm256_dpbusd_avx_epi32(b[r], v, right);
            }
        }
    }
    for (int r = 0; r < R; r++) {
        auto p = reinterpret_cast<__m256i *>(dst + r * 16);
        _mm256_store_si256(p, a[r]);
        _mm256_store_si256(p + 1, b[r]);
    }
}

#elif defined(__AVX2__) || defined(AF_SSSE3)
constexpr int Rows = 3;

#if defined(__AVX2__)
using Bytes = __m256i;
inline Bytes load_bytes(const int8_t *p) {
    return _mm256_load_si256(reinterpret_cast<const __m256i *>(p));
}
inline void store_sums(int32_t *p, Bytes v) {
    _mm256_store_si256(reinterpret_cast<__m256i *>(p), v);
}
inline Bytes repeat4(Packed x) {
    return _mm256_set1_epi32(x);
}
inline Bytes pairs(Bytes x, Bytes w) {
    return _mm256_maddubs_epi16(x, w);
}
inline Bytes combine(Bytes a, Bytes b) {
    return _mm256_add_epi16(a, b);
}
inline Bytes widen(Bytes acc, Bytes partial) {
    return _mm256_add_epi32(acc, _mm256_madd_epi16(partial, _mm256_set1_epi16(1)));
}
#else
using Bytes = __m128i;
inline Bytes load_bytes(const int8_t *p) {
    return _mm_load_si128(reinterpret_cast<const __m128i *>(p));
}
inline void store_sums(int32_t *p, Bytes v) {
    _mm_store_si128(reinterpret_cast<__m128i *>(p), v);
}
inline Bytes repeat4(Packed x) {
    return x;
}
inline Bytes pairs(Bytes x, Bytes w) {
    return _mm_maddubs_epi16(x, w);
}
inline Bytes combine(Bytes a, Bytes b) {
    return _mm_add_epi16(a, b);
}
inline Bytes widen(Bytes acc, Bytes partial) {
    return _mm_add_epi32(acc, _mm_madd_epi16(partial, _mm_set1_epi16(1)));
}
#endif

template <int K, int R>
[[gnu::noinline]] inline void dot(const Packed *q, const Tile *w, int32_t *dst) {
    constexpr int stride = K / 4;
    constexpr int columns = 2 * sizeof(Bytes) / sizeof(int32_t);
    for (int j = 0; j < 16; j += columns) {
        Bytes a[R] = {}, b[R] = {};
        if constexpr (R == Rows) {
            static_assert(K == D || K == 512);
            constexpr auto order = K == D ? channel_pairs : stem_pairs;
#pragma GCC unroll 64
            for (int k = 0; k < stride; k += 2) {
                int t = order[k], u = order[k + 1];
                auto l0 = load_bytes(w[t][j]), l1 = load_bytes(w[u][j]);
                auto r0 = load_bytes(w[t][j + columns / 2]);
                auto r1 = load_bytes(w[u][j + columns / 2]);
#pragma GCC unroll 3
                for (int r = 0; r < R; r++) {
                    auto x = repeat4(q[r * stride + t]), y = repeat4(q[r * stride + u]);
                    a[r] = widen(a[r], combine(pairs(x, l0), pairs(y, l1)));
                    b[r] = widen(b[r], combine(pairs(x, r0), pairs(y, r1)));
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
                    __asm__("" : "+x"(a[r]), "+x"(b[r]));
#endif
                }
            }
        } else {
#pragma GCC unroll 1
            for (int k = 0; k < stride; ++k) {
                auto left = load_bytes(w[k][j]);
                auto right = load_bytes(w[k][j + columns / 2]);
#pragma GCC unroll 4
                for (int r = 0; r < R; r++) {
                    auto x = repeat4(q[r * stride + k]);
                    a[r] = widen(a[r], pairs(x, left));
                    b[r] = widen(b[r], pairs(x, right));
                }
            }
        }
        for (int r = 0; r < R; r++) {
            store_sums(dst + r * 16 + j, a[r]);
            store_sums(dst + r * 16 + j + columns / 2, b[r]);
        }
    }
}

#elif defined(__aarch64__) || defined(_M_ARM64)
#ifdef AF_I8MM
constexpr int Rows = 6;

template <int K, int R> inline void dot(const Packed *q, const Tile *w, int32_t *dst) {
    constexpr int pairs = R / 2;
    int32x4_t acc[pairs][8] = {};
#pragma GCC unroll 1
    for (int k = 0; k < K / 8; ++k) {
        int8x16_t x[pairs];
        for (int r = 0; r < pairs; ++r)
            x[r] = vreinterpretq_s8_s32(vld1q_s32(q + r * (K / 2) + 4 * k));
#pragma GCC unroll 8
        for (int j = 0; j < 8; ++j) {
            auto v = vld1q_s8(w[2 * k + j / 4][4 * (j % 4)]);
#pragma GCC unroll 3
            for (int r = 0; r < pairs; ++r)
                acc[r][j] = vmmlaq_s32(acc[r][j], x[r], v);
        }
    }
    for (int r = 0; r < pairs; ++r)
        for (int j = 0; j < 8; j += 2) {
            auto a = acc[r][j], b = acc[r][j + 1];
            auto p = dst + 32 * r + 2 * j;
            vst1q_s32(p, vcombine_s32(vget_low_s32(a), vget_low_s32(b)));
            vst1q_s32(p + 16, vcombine_s32(vget_high_s32(a), vget_high_s32(b)));
        }
}
#elif defined(AF_DOTPROD)
constexpr int Rows = 5;
template <int K, int R> inline void dot(const Packed *q, const Tile *w, int32_t *dst) {
    constexpr int stride = K / 4;
    int32x4_t acc[R][4] = {};
    for (int k = 0; k < stride; k += 4) {
        int8x16_t v[R];
        for (int r = 0; r < R; r++)
            v[r] = vreinterpretq_s8_s32(vld1q_s32(q + r * stride + k));
#pragma GCC unroll 4
        for (int j = 0; j < 4; j++) {
            auto a = vld1q_s8(w[k][4 * j]), b = vld1q_s8(w[k + 1][4 * j]);
            auto c = vld1q_s8(w[k + 2][4 * j]), d = vld1q_s8(w[k + 3][4 * j]);
#pragma GCC unroll 6
            for (int r = 0; r < R; r++) {
                auto sum = vdotq_laneq_s32(acc[r][j], a, v[r], 0);
                sum = vdotq_laneq_s32(sum, b, v[r], 1);
                sum = vdotq_laneq_s32(sum, c, v[r], 2);
                acc[r][j] = vdotq_laneq_s32(sum, d, v[r], 3);
            }
        }
    }
    for (int r = 0; r < R; r++)
        for (int j = 0; j < 4; j++)
            vst1q_s32(dst + r * 16 + j * 4, acc[r][j]);
}

#else
constexpr int Rows = 4;

template <int K, int R> inline void dot(const Packed *q, const Tile *w, int32_t *dst) {
    constexpr int stride = K / 4, group = 2;
    static_assert(stride % group == 0);
    for (int j = 0; j < 16; j += 8) {
        int32x4_t acc[R][2] = {};
        for (int k = 0; k < stride; k += group) {
            int16x8_t lo[R][2] = {}, hi[R][2] = {};
#pragma GCC unroll 1
            for (int h = 0; h < group; h++) {
                int8x16_t wt[2] = {vld1q_s8(w[k + h][j]), vld1q_s8(w[k + h][j + 4])};
#pragma GCC unroll 4
                for (int r = 0; r < R; r++) {
                    auto v = vreinterpretq_s8_s32(vdupq_n_s32(q[r * stride + k + h]));
                    for (int t = 0; t < 2; t++) {
                        lo[r][t] = vmlal_s8(lo[r][t], vget_low_s8(v), vget_low_s8(wt[t]));
                        hi[r][t] = vmlal_high_s8(hi[r][t], v, wt[t]);
                    }
                }
            }
            for (int r = 0; r < R; r++)
                for (int t = 0; t < 2; t++)
                    acc[r][t] = vpadalq_s16(acc[r][t], vpaddq_s16(lo[r][t], hi[r][t]));
        }
        for (int r = 0; r < R; r++)
            for (int t = 0; t < 2; t++)
                vst1q_s32(dst + r * 16 + j + t * 4, acc[r][t]);
    }
}
#endif

#elif defined(__SSE2__) || defined(_M_X64)
constexpr int Rows = 2;

template <int K, int R> inline void dot(const Packed *q, const Tile *w, int32_t *dst) {
    constexpr int stride = K / 2;
    __m128i sums[R][4] = {};
#pragma GCC unroll 4
    for (int k = 0; k < stride; k++) {
        auto p = reinterpret_cast<const __m128i *>(w + k);
#pragma GCC unroll 4
        for (int t = 0; t < 4; t++) {
            auto wt = _mm_load_si128(p + t);
#pragma GCC unroll 2
            for (int r = 0; r < R; r++)
                sums[r][t] = _mm_add_epi32(sums[r][t], _mm_madd_epi16(q[r * stride + k], wt));
        }
    }
    std::memcpy(dst, sums, sizeof(sums));
}

#else
constexpr int Rows = 1;

template <int K, int R> inline void dot(const Packed *q, const Tile *w, int32_t *dst) {
    constexpr int stride = K / 4;
    auto p = reinterpret_cast<const int8_t *>(q);
    std::fill_n(dst, 16, 0);
    for (int k = 0; k < stride; k++)
        for (int j = 0; j < 16; j++)
            for (int h = 0; h < 4; h++)
                dst[j] += p[k * 4 + h] * w[k][j][h];
}
#endif

#if defined(__AVX2__) || defined(AF_SSSE3)
constexpr bool Unsigned = true;
#else
constexpr bool Unsigned = false;
#endif

template <int K> [[gnu::noinline]] inline float quantize(const float *x, Packed *q) {
#if defined(__AVX2__)
    auto a = _mm256_set1_ps(1.e-30f), b = a, c = a, d = a;
    auto magnitude = [](const float *p) {
        return _mm256_andnot_ps(_mm256_set1_ps(-0.f), _mm256_loadu_ps(p));
    };
    for (int j = 0; j < K; j += 32) {
        a = _mm256_max_ps(a, magnitude(x + j));
        b = _mm256_max_ps(b, magnitude(x + j + 8));
        c = _mm256_max_ps(c, magnitude(x + j + 16));
        d = _mm256_max_ps(d, magnitude(x + j + 24));
    }
    float peak = max8(_mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(c, d)));
#elif defined(AF_SIMD4)
    auto a = splat4(1.e-30f), b = a, c = a, d = a;
#if defined(__SSE2__) || defined(_M_X64)
    auto update = [](Float4 v, const float *p) {
        return _mm_max_ps(v, _mm_andnot_ps(_mm_set1_ps(-0.f), load4(p)));
    };
#else
    auto update = [](Float4 v, const float *p) { return vmaxq_f32(v, vabsq_f32(load4(p))); };
#endif
#pragma GCC unroll 1
    for (int j = 0; j < K; j += 16) {
        a = update(a, x + j);
        b = update(b, x + j + 4);
        c = update(c, x + j + 8);
        d = update(d, x + j + 12);
    }
#if defined(__SSE2__) || defined(_M_X64)
    auto v = _mm_max_ps(_mm_max_ps(a, b), _mm_max_ps(c, d));
    v = _mm_max_ps(v, _mm_movehl_ps(v, v));
    float peak = _mm_cvtss_f32(_mm_max_ss(v, _mm_shuffle_ps(v, v, 0x55)));
#else
    float peak = vmaxvq_f32(vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d)));
#endif
#else
    float peak = 1.e-30f;
#pragma omp simd reduction(max : peak)
    for (int j = 0; j < K; ++j)
        peak = std::max(peak, std::abs(x[j]));
#endif
    const float inv = 127.f / peak;
#if defined(__AVX2__)
    const auto order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int j = 0; j < K; j += 32) {
        auto read = [&](int t) {
            return _mm256_cvtps_epi32(
                _mm256_mul_ps(_mm256_loadu_ps(x + j + t), _mm256_set1_ps(inv)));
        };
        auto a = _mm256_packs_epi32(read(0), read(8));
        auto b = _mm256_packs_epi32(read(16), read(24));
        auto bytes = _mm256_xor_si256(_mm256_packs_epi16(a, b), _mm256_set1_epi32(input_mask));
        _mm256_store_si256(reinterpret_cast<__m256i *>(q + j / 4),
                           _mm256_permutevar8x32_epi32(bytes, order));
    }
#else
    for (int j = 0; j < K; j += 16) {
#ifdef AF_I8MM
        auto dst = q + j / 2;
#else
        auto dst = q + j / PackWidth;
#endif
#if defined(__SSE2__) || defined(_M_X64)
        auto read = [&](int t) {
            return _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(x + j + t), _mm_set1_ps(inv)));
        };
        auto a = _mm_packs_epi32(read(0), read(4)), b = _mm_packs_epi32(read(8), read(12));
        auto broadcast = [](Packed *p, __m128i v) {
            p[0] = _mm_shuffle_epi32(v, 0);
            p[1] = _mm_shuffle_epi32(v, 0x55);
            p[2] = _mm_shuffle_epi32(v, 0xaa);
            p[3] = _mm_shuffle_epi32(v, 0xff);
        };
#ifdef AF_SSSE3
        broadcast(dst, _mm_xor_si128(_mm_packs_epi16(a, b), _mm_set1_epi32(input_mask)));
#else
        auto pairs = [](__m128i v) {
            return _mm_shufflelo_epi16(_mm_shufflehi_epi16(v, 0xd8), 0xd8);
        };
        broadcast(dst, pairs(a));
        broadcast(dst + 4, pairs(b));
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
        auto read = [&](int t) {
            return vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j + t), inv)));
        };
        auto a = vmovn_s16(vcombine_s16(read(0), read(4)));
        auto b = vmovn_s16(vcombine_s16(read(8), read(12)));
#ifdef AF_I8MM
        vst1_s32(dst, vreinterpret_s32_s8(a));
        vst1_s32(dst + 4, vreinterpret_s32_s8(b));
#else
        vst1q_s32(dst, vreinterpretq_s32_s8(vcombine_s8(a, b)));
#endif
#else
        for (int t = 0; t < 16; t++)
            reinterpret_cast<int8_t *>(dst)[t] = int8_t(std::nearbyint(x[j + t] * inv));
#endif
    }
#endif
    return peak * (1.f / 127);
}

template <int K, int C, int R, bool residual>
[[gnu::noinline]] void project_rows(const Dense<K, C> &w, const float *x, float *out, int rows) {
    constexpr int stride = K / PackWidth;
    constexpr int width = C == M ? N : C;
    alignas(64) int32_t result[R * 16];
#ifdef AF_VECTOR_OPS
    constexpr int tile = K == 512 || C == M ? ProjectionRows : Batch;
    constexpr int capacity = R < Rows ? R : tile;
    static_assert(capacity % R == 0);
    assert(rows <= capacity);
    alignas(64) Packed input[capacity * stride];
    float scales[capacity];
    for (int r = 0; r < rows; ++r)
        scales[r] = quantize<K>(x + r * K, input + r * stride);
    if (rows % R)
        std::memset(input + rows * stride, 0, (R - rows % R) * stride * sizeof(Packed));
    for (int j = 0; j < width; j += 16) {
        for (int i = 0; i < rows; i += R) {
            const auto q = input + i * stride;
            const auto step = scales + i;
            const int n = std::min(R, rows - i);
#else
    for (int i = 0; i < rows; i += R) {
        alignas(64) Packed q[R * stride];
        float step[R];
        int n = std::min(R, rows - i);
#ifdef AF_I8MM
        static_assert(K % 16 == 0 && R % 2 == 0);
        if (n < R)
            std::memset(q + (R - 2) * stride, 0, 2 * stride * sizeof(Packed));
        for (int r = 0; r < n; r++) {
            auto dst = q + (r / 2) * (2 * stride) + (r % 2) * 2;
            step[r] = quantize<K>(x + (i + r) * K, dst);
        }
#else
        for (int r = 0; r < n; r++)
            step[r] = quantize<K>(x + (i + r) * K, q + r * stride);
        if (n < R)
            std::memset(q + n * stride, 0, (R - n) * stride * sizeof(Packed));
#endif
        for (int j = 0; j < width; j += 16) {
#endif
            dot<K, R>(q, w.blocks + j / 16 * stride, result);
#if defined(_MSC_VER) && !defined(__clang__) && defined(__AVX2__) && !defined(AF_AVXVNNI)
            static_assert(Unsigned);
            auto write8 = [&](int t) {
                const auto correction = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(w.correction + j + t));
                const auto scale = _mm256_loadu_ps(w.scale + j + t);
                const auto bias = _mm256_loadu_ps(w.bias + j + t);
                for (int r = 0; r < R && r < n; ++r) {
                    float *y = out + i * C + j + t + r * C;
                    const auto v = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(result + 16 * r + t));
                    const auto value = _mm256_cvtepi32_ps(_mm256_add_epi32(v, correction));
                    const auto factor = _mm256_mul_ps(_mm256_set1_ps(step[r]), scale);
                    const auto z = _mm256_add_ps(_mm256_mul_ps(value, factor), bias);
                    _mm256_storeu_ps(y, residual ? _mm256_add_ps(_mm256_loadu_ps(y), z) : z);
                }
            };
            write8(0);
            write8(8);
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#pragma GCC unroll 6
            for (int r = 0; r < n; r++) {
                float *y = out + (i + r) * C + j;
                for (int t = 0; t < 16; t += 4) {
                    auto v = vcvtq_f32_s32(vld1q_s32(result + 16 * r + t));
                    auto scale = vmulq_n_f32(vld1q_f32(w.scale + j + t), step[r]);
                    auto z = v * scale + vld1q_f32(w.bias + j + t);
                    vst1q_f32(y + t, residual ? vaddq_f32(vld1q_f32(y + t), z) : z);
                }
            }
#else
            for (int r = 0; r < n; r++) {
                float *y = out + (i + r) * C + j;
#pragma omp simd
                for (int t = 0; t < 16; t++) {
                    int v = result[16 * r + t] + (Unsigned ? w.correction[j + t] : 0);
                    float z = v * (step[r] * w.scale[j + t]) + w.bias[j + t];
                    y[t] = residual ? y[t] + z : z;
                }
            }
#endif
        }
    }
}

template <bool residual = false, int K, int C>
inline void project(const Dense<K, C> &w, const float *x, float *out, int rows) {
#ifdef AF_I8MM
    constexpr int small = 2, tail = 4;
#else
    constexpr int small = 1, tail = Rows == 3 ? 2 : std::max(1, Rows / 2);
#endif
    const int rem = rows % Rows;
    if (!rem || rem > tail)
        return project_rows<K, C, Rows, residual>(w, x, out, rows);
    const int count = rows - rem;
    if (count)
        project_rows<K, C, Rows, residual>(w, x, out, count);
    x += count * K;
    out += count * C;
    if (rem <= small)
        return project_rows<K, C, small, residual>(w, x, out, rem);
    project_rows<K, C, tail, residual>(w, x, out, rem);
}

}

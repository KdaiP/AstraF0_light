#pragma once

#include "model/weights.h"
#include "parallel.h"
#include "timing.h"
#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__SSE2__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#endif

#if defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__))
#define AF_VECTOR_OPS
#endif

namespace astra::AF_TARGET {
inline float ln(float x) {
    uint32_t w;
    std::memcpy(&w, &x, 4);
    int e = int(w >> 23) - 127;
    w = (w & 0x7fffff) | 0x3f800000;
    std::memcpy(&x, &w, 4);
    float y = (x - 1) / (x + 1), z = y * y;
    return e * .69314718056f +
           2 * y * (1 + z * (.3333333333f + z * (.2f + z * (.14285714f + z * .1111111f))));
}

#if defined(__AVX2__)
inline float max8(__m256 high) {
    auto v = _mm_max_ps(_mm256_castps256_ps128(high), _mm256_extractf128_ps(high, 1));
    v = _mm_max_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(_mm_max_ss(v, _mm_shuffle_ps(v, v, 0x55)));
}
#endif

inline bool silent_span(const float *x, int n) {
    return x[0] == 0 && x[n - 1] == 0 && !std::memcmp(x, x + 1, (n - 1) * sizeof(*x));
}

#if defined(AF_I8MM)
constexpr auto weight_layout = WeightLayout::I8mm;
#elif (defined(__SSE2__) || defined(_M_X64)) && !defined(__AVX2__) && !defined(AF_SSSE3)
constexpr auto weight_layout = WeightLayout::Sse2;
#else
constexpr auto weight_layout = WeightLayout::Standard;
#endif

#if defined(AF_SSSE3) || defined(AF_AVX512BW) ||                                                   \
    (defined(__AVX2__) && !defined(AF_AVXVNNI) && !defined(AF_WIDE))
#include "pairs.inc"
static_assert(sizeof(stem_pairs) / sizeof(int) == 512 / 4);
static_assert(sizeof(channel_pairs) / sizeof(int) == D / 4);
#endif

constexpr int32_t input_mask = int32_t(0x80808080U);

#if !defined(AF_VECTOR_OPS) &&                                                                     \
    (defined(__SSE2__) || defined(_M_X64) || defined(__aarch64__) || defined(_M_ARM64))
#define AF_SIMD4
#if defined(__SSE2__) || defined(_M_X64)
using Float4 = __m128;
inline Float4 splat4(float x) {
    return _mm_set1_ps(x);
}
inline Float4 mac4(Float4 a, Float4 b, Float4 c) {
    return _mm_add_ps(c, _mm_mul_ps(a, b));
}
inline Float4 mul4(Float4 a, Float4 b) {
    return _mm_mul_ps(a, b);
}
inline Float4 even4(const float *p) {
    return _mm_shuffle_ps(_mm_loadu_ps(p), _mm_loadu_ps(p + 4), 0x88);
}
inline Float4 load4(const float *p) {
    return _mm_loadu_ps(p);
}
inline void store4(float *p, Float4 x) {
    _mm_storeu_ps(p, x);
}
#else
using Float4 = float32x4_t;
inline Float4 splat4(float x) {
    return vdupq_n_f32(x);
}
inline Float4 mac4(Float4 a, Float4 b, Float4 c) {
    return vfmaq_f32(c, a, b);
}
inline Float4 mul4(Float4 a, Float4 b) {
    return vmulq_f32(a, b);
}
inline Float4 even4(const float *p) {
    return vld2q_f32(p).val[0];
}
inline Float4 load4(const float *p) {
    return vld1q_f32(p);
}
inline void store4(float *p, Float4 x) {
    vst1q_f32(p, x);
}
#endif

#endif

#ifdef AF_AMX
constexpr int Batch = 96, ProjectionRows = 32;
#elif defined(AF_WIDE)
constexpr int Batch = 48, ProjectionRows = 16;
#elif defined(AF_DOTPROD)
constexpr int Batch = 20, ProjectionRows = 10;
#else
constexpr int Batch = 24, ProjectionRows = 12;
#endif

inline int parallelism(size_t frames) {
#if defined(AF_AMX)
    if (frames < 192)
        return 1;
    return frames < 320 ? 3 : frames < 800 ? 4 : frames < 2200 ? 6 : 8;
#elif defined(AF_WIDE) && !defined(AF_AVX512BW)
    if (frames < 120)
        return 1;
    return frames < 224 ? 3 : frames < 416 ? 4 : frames < 1100 ? 6 : 8;
#else
    if (frames < 64)
        return 1;
    return frames < 128 ? 2 : frames < 224 ? 4 : frames < 384 ? 6 : 8;
#endif
}

constexpr int row_grain([[maybe_unused]] int rows) {
#ifdef AF_I8MM
    return 2;
#else
    return std::max(1, rows / 4);
#endif
}

inline int repeated_parallelism(size_t frames, int rows) {
#if defined(AF_AMX)
    if (frames <= 32)
        return 1;
    return int(std::clamp<size_t>((frames + rows - 1) / rows, 8, Team::maximum));
#elif defined(__SSE2__) || defined(_M_X64)
    const int extended = int(std::min<size_t>(Team::maximum, (frames + 3) / 4));
#if defined(AF_WIDE) && !defined(AF_AVX512BW)
    constexpr int limit = 14, serial = 16;
#elif !defined(__AVX2__) && !defined(AF_WIDE)
    constexpr int limit = 16, serial = 3;
#else
    constexpr int limit = 16, serial = 8;
#endif
    if (frames <= serial)
        return 1;
    const int grain = row_grain(rows);
    return int(std::min<size_t>((frames + grain - 1) / grain, std::max(limit, extended)));
#else
    const int per_worker = std::clamp(rows * 2, 8, 16);
    const int extended =
        int(std::min<size_t>(Team::maximum, (frames + per_worker - 1) / per_worker));
    if (frames < 224)
        return frames < 32 ? 1 : frames < 64 ? 4 : frames < 128 ? 6 : 8;
    return std::max(12, extended);
#endif
}

}

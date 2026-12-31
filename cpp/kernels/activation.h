#pragma once
#include "common.h"

namespace astra::AF_TARGET {
inline float sigmoid(float x) {
    float y = std::min(123.f, std::max(-123.f, -x * 1.44269504f)) + 127.f;
    int k = int(y);
    float t = (y - k) * .69314718f;
    uint32_t word = uint32_t(k) << 23;
    float gain;
    std::memcpy(&gain, &word, 4);
    float v = 1 + t * (1 + t * (.5f + t * (.16666667f + t * (.04166667f + t * .008333333f))));
    return 1 / (1 + gain * v);
}
#if defined(AF_WIDE)
static inline __m512 silu512(__m512 x) {
    alignas(64) static constexpr float c0[16] = {
        2.436470163e-05f, 1.023114724e-02f, 1.196588452e-01f, 3.337717500e-01f,
        5.124755654e-01f, 5.727790633e-01f, 5.313983400e-01f, 4.385194426e-01f,
        3.345711922e-01f, 2.414411427e-01f, 1.671432788e-01f, 1.120270836e-01f,
        7.315721876e-02f, 4.675830785e-02f, 2.934907845e-02f, 1.813817160e-02f};
    alignas(64) static constexpr float c1[16] = {
        4.992349863e-01f,  4.546218035e-01f,  2.459114656e-01f,  -6.255592371e-03f,
        -1.578708430e-01f, -1.983877477e-01f, -1.770158299e-01f, -1.355386405e-01f,
        -9.518167201e-02f, -6.325150765e-02f, -4.045474455e-02f, -2.515436507e-02f,
        -1.530333378e-02f, -9.148970927e-03f, -5.391548787e-03f, -3.139099470e-03f};
    alignas(64) static constexpr float c2[16] = {
        -2.458139399e-01f, -1.962686874e-01f, -9.536186069e-02f, -2.073972125e-02f,
        1.149231451e-02f,  1.829977820e-02f,  1.553907563e-02f,  1.090491441e-02f,
        6.985601421e-03f,  4.247521515e-03f,  2.498221800e-03f,  1.436059615e-03f,
        8.117575634e-04f,  4.529940221e-04f,  2.502183704e-04f,  1.370631686e-04f};
    auto a = _mm512_min_ps(_mm512_abs_ps(x), _mm512_set1_ps(10.500000000f));
    auto k = _mm512_castps_si512(
        _mm512_fmadd_round_ps(a, _mm512_set1_ps(1.452380952f), _mm512_set1_ps(12582912.f),
                              _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    auto poly = _mm512_permutexvar_ps(k, _mm512_load_ps(c2));
    poly = _mm512_fmadd_ps(a, poly, _mm512_permutexvar_ps(k, _mm512_load_ps(c1)));
    poly = _mm512_fmadd_ps(a, poly, _mm512_permutexvar_ps(k, _mm512_load_ps(c0)));
    return _mm512_max_ps(x, _mm512_setzero_ps()) - poly;
}
#elif defined(__AVX2__)
static inline __m256 gate256(__m256 x) {
    const auto one = _mm256_set1_ps(1.f);
    auto y = _mm256_max_ps(_mm256_set1_ps(-123.f), _mm256_mul_ps(x, _mm256_set1_ps(-1.44269504f)));
    y = _mm256_add_ps(_mm256_min_ps(_mm256_set1_ps(123.f), y), _mm256_set1_ps(127.f));
    auto i = _mm256_cvttps_epi32(y);
    auto t = _mm256_mul_ps(_mm256_sub_ps(y, _mm256_cvtepi32_ps(i)), _mm256_set1_ps(.69314718f));
    auto gain = _mm256_castsi256_ps(_mm256_slli_epi32(i, 23));
    auto v = _mm256_fmadd_ps(t, _mm256_set1_ps(.008333333f), _mm256_set1_ps(.04166667f));
    v = _mm256_fmadd_ps(t, v, _mm256_set1_ps(.16666667f));
    v = _mm256_fmadd_ps(t, v, _mm256_set1_ps(.5f));
    v = _mm256_fmadd_ps(t, v, one);
    v = _mm256_fmadd_ps(t, v, one);
    return _mm256_div_ps(one, _mm256_fmadd_ps(gain, v, one));
}
#elif defined(AF_SIMD4)
inline Float4 gate4(Float4 x) {
    auto z = mul4(x, splat4(-1.44269504f));
#if defined(__SSE2__) || defined(_M_X64)
    auto y = _mm_max_ps(splat4(-123.f), z);
    y = _mm_add_ps(_mm_min_ps(splat4(123.f), y), splat4(127.f));
    auto k = _mm_cvttps_epi32(y);
    auto t = mul4(_mm_sub_ps(y, _mm_cvtepi32_ps(k)), splat4(.69314718f));
    auto gain = _mm_castsi128_ps(_mm_slli_epi32(k, 23));
#else
    auto y = vmaxq_f32(splat4(-123.f), z);
    y = vaddq_f32(vminq_f32(splat4(123.f), y), splat4(127.f));
    auto k = vcvtq_s32_f32(y);
    auto t = mul4(vsubq_f32(y, vcvtq_f32_s32(k)), splat4(.69314718f));
    auto gain = vreinterpretq_f32_s32(vshlq_n_s32(k, 23));
#endif
    const auto one = splat4(1.f);
    auto v = mac4(t, splat4(.008333333f), splat4(.04166667f));
    v = mac4(t, v, splat4(.16666667f));
    v = mac4(t, v, splat4(.5f));
    v = mac4(t, v, one);
    v = mac4(t, v, one);
#if defined(__SSE2__) || defined(_M_X64)
    return _mm_div_ps(one, mac4(gain, v, one));
#else
    return vdivq_f32(one, mac4(gain, v, one));
#endif
}
#endif

template <int Width, bool gated = false>
inline void activate(float *out, const float *g, const float *value = nullptr) {
#if defined(AF_WIDE)
    for (int i = 0; i < Width; i += 16) {
        auto y = silu512(_mm512_loadu_ps(g + i));
        if constexpr (gated)
            y *= _mm512_loadu_ps(value + i);
        _mm512_storeu_ps(out + i, y);
    }
#elif defined(__AVX2__)
#pragma GCC unroll 4
    for (int i = 0; i < Width; i += 8) {
        auto x = _mm256_loadu_ps(g + i);
        auto y = _mm256_mul_ps(x, gate256(x));
        if constexpr (gated)
            y = _mm256_mul_ps(y, _mm256_loadu_ps(value + i));
        _mm256_storeu_ps(out + i, y);
    }
#elif defined(AF_SIMD4)
    for (int i = 0; i < Width; i += 4) {
        auto x = load4(g + i);
        auto y = mul4(x, gate4(x));
        if constexpr (gated)
            y = mul4(y, load4(value + i));
        store4(out + i, y);
    }
#else
    for (int i = 0; i < Width; ++i) {
        float y = g[i] * sigmoid(g[i]);
        out[i] = gated ? y * value[i] : y;
    }
#endif
}

inline float relu_dot16(const float *x, const float *w, float score) {
#if defined(__GNUC__) && !defined(__clang__) && defined(__SSE2__)
#if defined(AF_WIDE)
    constexpr int lanes = 16;
#elif defined(__AVX2__)
    constexpr int lanes = 8;
#else
    constexpr int lanes = 4;
#endif
    float part[lanes] = {};
    for (int k = 0; k < 16; k++)
        part[k % lanes] += std::max(0.f, x[k]) * w[k];
    for (float v : part)
        score += v;
#elif defined(__clang__) && defined(__SSE2__) && !defined(__AVX2__)
    float part[4];
    auto product = [&](int k) { return std::max(0.f, x[k]) * w[k]; };
    for (int i = 0; i < 4; ++i)
        part[i] = (product(i) + product(i + 8)) + (product(i + 4) + product(i + 12));
    score += part[0] + part[1] + part[2] + part[3];
#else
#pragma omp simd reduction(+ : score)
    for (int k = 0; k < 16; k++)
        score += std::max(0.f, x[k]) * w[k];
#endif
    return score;
}
}

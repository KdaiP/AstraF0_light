#pragma once
#include "activation.h"

namespace astra::AF_TARGET {
struct Stem {
    float offset[8];
#ifdef AF_WIDE
    uint32_t packed_filter[9][8];
    float filter_scale[8];
#else
    float filters[8][15];
#endif

    explicit Stem(const Weights &weights) {
        std::copy_n(weights.offset, 8, offset);
        const auto &w = weights.filters;
#if defined(AF_WIDE)
        for (int l = 0; l < 8; l++) {
            float peak = 1e-8f, sum = 1e-8f;
            for (float z : w[l]) {
                peak = std::max(std::abs(z), peak);
                sum += std::abs(z);
            }
            float inv = std::min(32767.f / peak, 65520.f / sum);
            filter_scale[l] = 1.f / (inv * 2048.f);
            for (int i = 0; i < 5; i += 2)
                for (int j = 0; j < 3; j++) {
                    auto one = [&](int q) {
                        return q < 5 ? uint32_t(int(std::nearbyint(inv * w[l][3 * q + j]))) & 65535u
                                     : 0u;
                    };
                    packed_filter[i / 2 * 3 + j][l] = one(i) | (one(i + 1) << 16);
                }
        }
#else
        std::memcpy(filters, w, sizeof(filters));
#endif
    }
    [[gnu::noinline]] void operator()(const float *__restrict src, int first, int m, int frames,
                                      bool reverse, float *__restrict out) const {
#if defined(AF_WIDE)
        alignas(64) int16_t q[(ProjectionRows + 2) * 132];
        auto mel = q;
#else
        alignas(64) float mel[(ProjectionRows + 2) * 132];
#endif
        for (int t = 0; t < m + 2; t++) {
            int i = first + t - 1;
            auto dst = mel + t * 132;
            if (i < 0 || i >= frames) {
                std::fill_n(dst, 132, 0);
                continue;
            }
            const float *row = src + (reverse ? frames - 1 - i : i) * 128;
            dst[0] = dst[1] = dst[130] = dst[131] = 0;
#if defined(AF_WIDE)
            for (int j = 0; j < 128; j += 16) {
                auto x = _mm512_loadu_ps(row + j) * 2048.f;
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 2 + j),
                                    _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(x)));
            }
#else
            std::copy_n(row, 128, dst + 2);
#endif
        }
#if defined(AF_WIDE)
        for (int t = 0; t < m; t++) {
            float *row = out + t * 512;
            for (int k = 0; k < 64; k += 16) {
                __m512i v[8] = {};
#pragma GCC unroll 3
                for (int i = 0; i < 3; i++) {
#pragma GCC unroll 3
                    for (int j = 0; j < 3; j++) {
                        auto x = _mm512_loadu_si512(q + (t + j) * 132 + 2 * k + 2 * i);
#pragma GCC unroll 8
                        for (int l = 0; l < 8; l++) {
                            auto w = _mm512_set1_epi32(packed_filter[i * 3 + j][l]);
#ifdef AF_AVX512BW
                            v[l] = _mm512_add_epi32(v[l], _mm512_madd_epi16(x, w));
#else
                            v[l] = _mm512_dpwssd_epi32(v[l], x, w);
#endif
                        }
                    }
                }
#pragma GCC unroll 8
                for (int l = 0; l < 8; l++) {
                    auto y = _mm512_cvtepi32_ps(v[l]) * filter_scale[l] + offset[l];
                    _mm512_storeu_ps(row + 64 * l + k, y);
                }
            }
            activate<512>(row, row);
        }
#else
        for (int t = 0; t < m; t++) {
            float *row = out + t * 512;
#if defined(__AVX2__)
            for (int k = 0; k < 64; k += 8) {
                __m256 v[8];
                for (int l = 0; l < 8; l++)
                    v[l] = _mm256_set1_ps(offset[l]);
                for (int i = 0; i < 5; i++)
                    for (int j = 0; j < 3; j++) {
                        auto p = mel + (t + j) * 132 + 2 * k + i;
                        auto x =
                            _mm256_shuffle_ps(_mm256_loadu_ps(p), _mm256_loadu_ps(p + 8), 0x88);
#pragma GCC unroll 8
                        for (int l = 0; l < 8; l++)
                            v[l] = _mm256_fmadd_ps(_mm256_set1_ps(filters[l][i * 3 + j]), x, v[l]);
                    }
                for (int l = 0; l < 8; l++)
                    _mm256_storeu_ps(row + 64 * l + k, _mm256_castpd_ps(_mm256_permute4x64_pd(
                                                           _mm256_castps_pd(v[l]), 0xd8)));
            }
#elif defined(AF_SIMD4)
            for (int k = 0; k < 64; k += 4) {
                Float4 v[8];
                for (int l = 0; l < 8; l++)
                    v[l] = splat4(offset[l]);
                for (int i = 0; i < 5; i++)
                    for (int j = 0; j < 3; j++) {
                        auto x = even4(mel + (t + j) * 132 + 2 * k + i);
#pragma GCC unroll 8
                        for (int l = 0; l < 8; l++)
                            v[l] = mac4(x, splat4(filters[l][3 * i + j]), v[l]);
                    }
                for (int l = 0; l < 8; l++)
                    store4(row + 64 * l + k, v[l]);
            }
#else
            for (int l = 0; l < 8; l++) {
                auto dst = row + 64 * l;
                std::fill_n(dst, 64, offset[l]);
                for (int i = 0; i < 5; i++)
                    for (int j = 0; j < 3; j++) {
                        auto src = mel + (t + j) * 132 + i;
                        float w = filters[l][i * 3 + j];
#pragma omp simd
                        for (int k = 0; k < 64; k++)
                            dst[k] += w * src[k * 2];
                    }
            }
#endif
            activate<512>(row, row);
        }
#endif
    }
};

}

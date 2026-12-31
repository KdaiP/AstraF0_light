#pragma once
#include "common.h"

namespace astra::AF_TARGET {
struct Convolution {
#ifdef AF_AMX
    static constexpr int stride = D / 2;
    float filter[31][stride], bias[stride];
    explicit Convolution(const Layer &l) {
        for (int j = 0; j < D; j += 16) {
            store_half(bias + j / 2, _mm512_loadu_ps(l.bias + j));
            for (int k = 0; k < 31; k++)
                store_half(filter[k] + j / 2, _mm512_loadu_ps(l.filter[k] + j));
        }
    }
    static void store_half(float *dst, __m512 v) {
        auto h = _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        std::memcpy(dst, &h, sizeof h);
    }
    using Vector = __m512i;
    static Vector load(const float *p) { return _mm512_loadu_si512(p); }
    static Vector mac(Vector a, Vector b, Vector c) {
        __asm__("vfmadd231ph %2,%1,%0" : "+v"(c) : "v"(a), "v"(b));
        return c;
    }
    static void store(float *p, Vector x) {
        _mm512_storeu_ps(p, _mm512_cvtph_ps(_mm512_castsi512_si256(x)));
        _mm512_storeu_ps(p + 16, _mm512_cvtph_ps(_mm512_extracti64x4_epi64(x, 1)));
    }
#else
    static constexpr int stride = D;
    const float (&filter)[31][D];
    const float *bias;
    explicit Convolution(const Layer &l) : filter(l.filter), bias(l.bias) {}
#endif

    static void prepare(const float *p, float *row, float s) {
#ifdef AF_AMX
        for (int j = 0; j < D; j += 16)
            store_half(row + j / 2, _mm512_loadu_ps(p + j) * _mm512_set1_ps(s));
#else
#pragma omp simd
        for (int j = 0; j < D; j++)
            row[j] = s * p[j];
#endif
    }

#ifdef AF_WIDE
    static constexpr int block = 12;
#ifndef AF_AMX
    using Vector = __m512;
    static Vector load(const float *p) { return _mm512_loadu_ps(p); }
    static Vector mac(Vector a, Vector b, Vector c) { return c + a * b; }
    static void store(float *p, Vector v) { _mm512_storeu_ps(p, v); }
#endif
    void blocks(const float *a, float *b, int size) const {
        constexpr int width = 16;
        for (int i = 0; i < size; i += block) {
            for (int j = 0; j < stride; j += width) {
                constexpr int group = 6;
                Vector out[block], in[block + group - 1];
#pragma GCC unroll 32
                for (int r = 0; r < block; r++) {
                    out[r] = load(bias + j);
                    if (r + 1 < block)
                        in[r] = load(a + (i + r) * stride + j);
                }
                auto pass = [&](int k, int taps) __attribute__((always_inline)) {
#pragma GCC unroll 6
                    for (int h = 0; h < taps; h++)
                        in[block - 1 + h] = load(a + (i + k + block - 1 + h) * stride + j);
#pragma GCC unroll 6
                    for (int h = 0; h < taps; h++) {
                        Vector w = load(filter[k + h] + j);
#pragma GCC unroll 32
                        for (int r = 0; r < block; r++) {
                            out[r] = mac(in[r + h], w, out[r]);
                        }
                    }
#pragma GCC unroll 32
                    for (int r = 0; r < block - 1; r++)
                        in[r] = in[r + taps];
                };
                pass(0, 1);
#pragma GCC unroll 1
                for (int k = 1; k < 31; k += group)
                    pass(k, group);
#pragma GCC unroll 32
                for (int r = 0; r < block; r++) {
                    store(b + (i + r) * D + j * (D / stride), out[r]);
                }
            }
        }
    }
#elif defined(__AVX2__) || defined(AF_SIMD4)
#if defined(__AVX2__)
    using Vector = __m256;
    static constexpr int block = 8;
    static Vector load(const float *p) { return _mm256_loadu_ps(p); }
    static void store(float *p, Vector v) { _mm256_storeu_ps(p, v); }
    static Vector mac(Vector a, Vector b, Vector c) { return _mm256_fmadd_ps(a, b, c); }
#else
    using Vector = Float4;
    static constexpr int block = 4;
    static Vector load(const float *p) { return load4(p); }
    static void store(float *p, Vector v) { store4(p, v); }
    static Vector mac(Vector a, Vector b, Vector c) { return mac4(a, b, c); }
#endif
    void blocks(const float *a, float *b, int size) const {
        constexpr int lanes = sizeof(Vector) / sizeof(float);
        for (int i = 0; i < size; i += block) {
            for (int j = 0; j < D; j += lanes) {
                Vector acc[block];
                for (auto &v : acc)
                    v = load(bias + j);
#ifdef __AVX2__
#pragma GCC unroll 31
#endif
                for (int k = 0; k < 31; k++) {
                    auto w = load(filter[k] + j);
#pragma GCC unroll 8
                    for (int r = 0; r < block; r++)
                        acc[r] = mac(w, load(a + (i + k + r) * D + j), acc[r]);
                }
                for (int r = 0; r < block; r++)
                    store(b + (i + r) * D + j, acc[r]);
            }
        }
    }
#else
    static constexpr int block = 1;
    void blocks(const float *a, float *b, int size) const {
        for (int i = 0; i < size; i++) {
            float *__restrict out = b + i * D;
            std::copy_n(bias, D, out);
            for (int k = 0; k < 31; k++) {
                auto y = a + (k + i) * D;
#pragma omp simd
                for (int j = 0; j < D; j++)
                    out[j] += filter[k][j] * y[j];
            }
        }
    }
#endif
#if defined(AF_WIDE) || defined(__AVX2__) || defined(AF_SIMD4)
    [[gnu::noinline]] void short_rows(const float *a, float *b, int rows, int pos,
                                      int frames) const {
        constexpr int lanes = sizeof(Vector) / sizeof(float), group = 5;
        static_assert(stride % (lanes * group) == 0);
        for (int r = 0; r < rows; ++r) {
            int first = std::max(0, 15 - pos - r);
            int end = std::min(31, 15 + frames - pos - r);
            for (int j = 0; j < stride; j += group * lanes) {
                Vector sum[group];
#pragma GCC unroll 5
                for (int k = 0; k < group; ++k)
                    sum[k] = load(bias + j + k * lanes);
#pragma GCC unroll 2
                for (int i = first; i < end; ++i) {
#pragma GCC unroll 5
                    for (int k = 0; k < group; ++k) {
                        int c = j + k * lanes;
                        sum[k] = mac(load(a + (i + r) * stride + c), load(filter[i] + c), sum[k]);
                    }
                }
#pragma GCC unroll 5
                for (int k = 0; k < group; ++k)
                    store(b + r * D + (j + k * lanes) * (D / stride), sum[k]);
            }
        }
    }
#else
    void short_rows(const float *a, float *b, int rows, int pos, int frames) const {
        for (int r = 0; r < rows; ++r) {
            auto out = b + r * D;
            std::copy_n(bias, D, out);
            for (int k = std::max(0, 15 - pos - r); k < std::min(31, 15 + frames - pos - r); ++k)
                for (int j = 0; j < D; ++j)
                    out[j] += filter[k][j] * a[(r + k) * D + j];
        }
    }
#endif

    void operator()(const float *a, float *b, int size, [[maybe_unused]] int pos,
                    [[maybe_unused]] int frames) const {
#if defined(AF_WIDE) || defined(__AVX2__) || defined(AF_SIMD4)
        const int tail = size % block;
        if (tail && tail <= block / 2) {
            const int full = size - tail;
            if (full)
                blocks(a, b, full);
            return short_rows(a + full * stride, b + full * D, tail, pos + full, frames);
        }
#endif
        blocks(a, b, size);
    }
};

}

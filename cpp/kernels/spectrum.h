#pragma once
#include "common.h"
#include "parallel.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <algorithm>

namespace astra::AF_TARGET {
constexpr int mel_bins = 128;
struct Band {
    uint16_t first, count, offset;
};
struct FFT {
    static constexpr int L = 512;

#ifdef AF_WIDE
    static constexpr int B = 16;
#else
    static constexpr int B = 8;
#endif
    static constexpr int hop = hop_length;
    static constexpr int extra = (2 * L - 1) / hop;
    static_assert(hop % B == 0 && extra <= B);
    alignas(64) float window[1024], c[L], s[L], u[L / 2 + 1], v[L / 2 + 1];
    uint16_t rev[L], separate[L];
    Band bands[mel_bins];
    float weight[2 * (L + 1)];
    [[gnu::cold]] FFT() {
        constexpr double pi = 3.14159265358979323846;
        for (int j = 0; j < L; j++) {
            if (j <= L / 2) {
                u[j] = std::cos(pi * j / L);
                v[j] = std::sin(pi * j / L);
            }
            int r = 0;
            for (int k = 1; k < L; k *= 2)
                r = r * 2 + !!(j & k);

#if defined(AF_VECTOR_OPS) || defined(AF_SIMD4)
            rev[j] = (2 * r % hop) * (2 * B) + 2 * r / hop;
            separate[j] = direct ? r : 2 * r * B;
            int pair = r;
#else
            rev[j] = r;
            int pair = j;
#endif
            for (int k = 0; k < 2; ++k)
                window[2 * j + k] = .5f - .5f * std::cos(2 * pi * (2 * pair + k) / 1024);
        }
        for (int i = 1; i < L; i *= 2)
            for (int j = 0; j < i; j++) {
                c[i + j] = std::cos(pi * j / i);
                s[i + j] = -std::sin(pi * j / i);
            }
#ifdef AF_VECTOR_OPS
        for (int h = 8; h <= 128; h *= 4)
            for (int j = 0; j < h; ++j) {
                c[3 * h + j] = std::cos(pi * 3 * j / (2 * h));
                s[3 * h + j] = -std::sin(pi * 3 * j / (2 * h));
            }
#endif
        double edge[130];
        double high = 15 + std::log(8.) * (27 / std::log(6.4));
        for (int i = 0; i < 130; i++) {
            double z = .3 + (high - .3) * i / 129;
            edge[i] = z < 15 ? z * (200. / 3) : 1000 * std::exp((z - 15) * std::log(6.4) / 27);
        }
        int offset = 0;
        for (int k = 0; k < mel_bins; k++) {
            auto &b = bands[k];
            b.first = int(edge[k] * 1024 / sample_rate) + 1;
            b.offset = offset;
            for (int i = b.first; i <= L && i * 15.625 < edge[k + 2]; i++) {
                double f = i * 15.625;
                weight[offset++] = std::min((f - edge[k]) / (edge[k + 1] - edge[k]),
                                            (edge[k + 2] - f) / (edge[k + 2] - edge[k + 1])) *
                                   2 / (edge[k + 2] - edge[k]);
            }
            b.count = offset - b.offset;
        }
    }
#ifdef AF_WIDE
    using Vec = __m512;
    static Vec load(const float *p) { return _mm512_loadu_ps(p); }
    static void store(float *p, Vec x) { _mm512_storeu_ps(p, x); }
    static Vec broadcast(float v) { return _mm512_set1_ps(v); }
    static Vec magnitude_sqrt(Vec v) { return v * _mm512_rsqrt14_ps(v); }

    [[gnu::always_inline]] static inline void transpose(__m512 (&x)[16]) {
        __m512 a[16];
#pragma GCC unroll 8
        for (int i = 0; i < 16; i += 2) {
            a[i] = _mm512_unpacklo_ps(x[i], x[i + 1]);
            a[i + 1] = _mm512_unpackhi_ps(x[i], x[i + 1]);
        }
#pragma GCC unroll 4
        for (int i = 0; i < 16; i += 4) {
            x[i] = _mm512_shuffle_ps(a[i], a[i + 2], 0x44);
            x[i + 1] = _mm512_shuffle_ps(a[i], a[i + 2], 0xee);
            x[i + 2] = _mm512_shuffle_ps(a[i + 1], a[i + 3], 0x44);
            x[i + 3] = _mm512_shuffle_ps(a[i + 1], a[i + 3], 0xee);
        }
#pragma GCC unroll 4
        for (int i = 0; i < 4; i++) {
            a[i] = _mm512_shuffle_f32x4(x[i], x[i + 4], 0x88);
            a[i + 4] = _mm512_shuffle_f32x4(x[i], x[i + 4], 0xdd);
            a[i + 8] = _mm512_shuffle_f32x4(x[i + 8], x[i + 12], 0x88);
            a[i + 12] = _mm512_shuffle_f32x4(x[i + 8], x[i + 12], 0xdd);
            x[i] = _mm512_shuffle_f32x4(a[i], a[i + 8], 0x88);
            x[i + 4] = _mm512_shuffle_f32x4(a[i + 4], a[i + 12], 0x88);
            x[i + 8] = _mm512_shuffle_f32x4(a[i], a[i + 8], 0xdd);
            x[i + 12] = _mm512_shuffle_f32x4(a[i + 4], a[i + 12], 0xdd);
        }
    }
#elif defined(AF_VECTOR_OPS)
    using Vec = __m256;
    static Vec load(const float *p) { return _mm256_loadu_ps(p); }
    static void store(float *p, Vec x) { _mm256_storeu_ps(p, x); }
    static Vec broadcast(float v) { return _mm256_set1_ps(v); }
    static Vec magnitude_sqrt(Vec v) { return _mm256_sqrt_ps(v); }

    static void transpose(Vec (&x)[8]) {
        Vec a[8], b[8];
        for (int i = 0; i < 8; i += 2) {
            a[i] = _mm256_unpacklo_ps(x[i], x[i + 1]);
            a[i + 1] = _mm256_unpackhi_ps(x[i], x[i + 1]);
        }
        for (int i = 0; i < 8; i += 4) {
            b[i] = _mm256_shuffle_ps(a[i], a[i + 2], 0x44);
            b[i + 1] = _mm256_shuffle_ps(a[i], a[i + 2], 0xee);
            b[i + 2] = _mm256_shuffle_ps(a[i + 1], a[i + 3], 0x44);
            b[i + 3] = _mm256_shuffle_ps(a[i + 1], a[i + 3], 0xee);
        }
        for (int i = 0; i < 4; i++) {
            x[i] = _mm256_permute2f128_ps(b[i], b[i + 4], 0x20);
            x[i + 4] = _mm256_permute2f128_ps(b[i], b[i + 4], 0x31);
        }
    }
#endif
    static constexpr int edge = (B + extra) * hop;
    static_assert(edge % B == 0 && edge >= (B - 1) * hop + 1024);
    static constexpr int bins = (L + 1) * B;
#if defined(AF_VECTOR_OPS)
    static constexpr bool direct = B == 16;
#else
    static constexpr bool direct = false;
#endif
    static constexpr int independent_floats = bins + (direct ? 0 : 2 * L * B);
#if defined(AF_VECTOR_OPS) || defined(AF_SIMD4)
    static_assert(bins >= edge);
    static constexpr int work_floats = bins + 2 * hop * B;
#else
    static constexpr int work_floats = bins + edge;
#endif
    using Row = float[B];
#ifdef AF_SIMD4
    static void transpose4(Float4 (&v)[4]) {
#if defined(__SSE2__) || defined(_M_X64)
        _MM_TRANSPOSE4_PS(v[0], v[1], v[2], v[3]);
#else
        auto a = vtrnq_f32(v[0], v[1]);
        auto b = vtrnq_f32(v[2], v[3]);
        for (int i = 0; i < 2; i++) {
            v[i] = vcombine_f32(vget_low_f32(a.val[i]), vget_low_f32(b.val[i]));
            v[i + 2] = vcombine_f32(vget_high_f32(a.val[i]), vget_high_f32(b.val[i]));
        }
#endif
    }
#endif

    static void reflect(const float *x, int n, float *pad, int64_t off, int span) {
        if (n < 2) {
            std::fill_n(pad, span, n ? x[0] : 0.f);
            return;
        }
        const int period = 2 * (n - 1);
        int phase = int(off % period);
        if (phase < 0)
            phase += period;
        for (int i = 0; i < span;) {
            bool backwards = phase >= n - 1;
            int run = std::min(span - i, (backwards ? period : n - 1) - phase);
            if (backwards) {
                const float *end = x + (period - phase + 1);
                std::reverse_copy(end - run, end, pad + i);
            } else {
                std::copy_n(x + phase, run, pad + i);
            }
            i += run;
            phase = backwards ? 0 : n - 1;
        }
    }

#if defined(AF_VECTOR_OPS) || defined(AF_SIMD4)
    [[gnu::noinline]] void transpose_frames(const float *const *frames, int count, float *slots,
                                            [[maybe_unused]] Row *a,
                                            [[maybe_unused]] Row *b) const {
#ifdef AF_VECTOR_OPS
        for (int i = 0; i < 2 * L; i += B) {
            Vec v[B];
            for (int j = 0; j < B; ++j)
                v[j] = j < count ? load(frames[j] + i) : Vec{};
            transpose(v);
            if constexpr (direct) {
                for (int j = 0; j < B; j += 2) {
                    int k = separate[(i + j) / 2];
                    store(a[k], v[j]);
                    store(b[k], v[j + 1]);
                }
            } else {
                for (int j = 0; j < B; ++j)
                    store(slots + (i + j) * B, v[j]);
            }
        }
#else
        for (int i = 0; i < 2 * L; i += 4) {
            for (int j = 0; j < B; j += 4) {
                Float4 v[4];
                for (int k = 0; k < 4; ++k)
                    v[k] = j + k < count ? load4(frames[j + k] + i) : splat4(0.f);
                transpose4(v);
                for (int k = 0; k < 4; ++k)
                    store4(slots + (i + k) * B + j, v[k]);
            }
        }
#endif
    }
#endif

#if defined(_MSC_VER) && !defined(__clang__) && defined(__AVX2__) && !defined(AF_AVXVNNI)
    // Each lane is a separate frame. Preserve the scalar radix order and rounding.
    void transform8(Row *a, Row *b) const {
        static_assert(B == 8);
        using V = __m256;
        const auto load = [](const float *x) { return _mm256_loadu_ps(x); };
        const auto store = [](float *x, V y) { _mm256_storeu_ps(x, y); };
        const auto add = [](V x, V y) { return _mm256_add_ps(x, y); };
        const auto sub = [](V x, V y) { return _mm256_sub_ps(x, y); };
        const auto mul = [](float x, V y) { return _mm256_mul_ps(_mm256_set1_ps(x), y); };
        for (int k = 0; k < L; k += 2) {
            const V ar = load(a[k]), br = load(a[k + 1]);
            const V ai = load(b[k]), bi = load(b[k + 1]);
            store(a[k + 1], sub(ar, br));
            store(b[k + 1], sub(ai, bi));
            store(a[k], add(ar, br));
            store(b[k], add(ai, bi));
        }
        for (int h = 2; h < L; h *= 4)
            for (int i = 0; i < L; i += 4 * h)
                for (int j = 0; j < h; ++j) {
                    const int k = i + j;
                    const float w = c[h + j], z = s[h + j];
                    const float u0 = c[2 * h + j], v0 = s[2 * h + j];
                    const float u1 = c[3 * h + j], v1 = s[3 * h + j];
                    const V ar = load(a[k]), ai = load(b[k]);
                    const V br = load(a[k + h]), bi = load(b[k + h]);
                    const V cr = load(a[k + 2 * h]), ci = load(b[k + 2 * h]);
                    const V dr = load(a[k + 3 * h]), di = load(b[k + 3 * h]);
                    const V r = sub(mul(w, br), mul(z, bi)), f = add(mul(w, bi), mul(z, br));
                    const V x = sub(mul(w, dr), mul(z, di)), y = add(mul(w, di), mul(z, dr));
                    const V r0 = sub(mul(u0, add(cr, x)), mul(v0, add(ci, y)));
                    const V i0 = add(mul(u0, add(ci, y)), mul(v0, add(cr, x)));
                    const V r1 = sub(mul(u1, sub(cr, x)), mul(v1, sub(ci, y)));
                    const V i1 = add(mul(u1, sub(ci, y)), mul(v1, sub(cr, x)));
                    store(a[k], add(add(ar, r), r0));
                    store(b[k], add(add(ai, f), i0));
                    store(a[k + h], add(sub(ar, r), r1));
                    store(b[k + h], add(sub(ai, f), i1));
                    store(a[k + 2 * h], sub(add(ar, r), r0));
                    store(b[k + 2 * h], sub(add(ai, f), i0));
                    store(a[k + 3 * h], sub(sub(ar, r), r1));
                    store(b[k + 3 * h], sub(sub(ai, f), i1));
                }
        store(a[L], load(a[0]));
        store(b[L], load(b[0]));
        const auto magnitude = [](V r, V f) {
            const V power = _mm256_add_ps(_mm256_mul_ps(r, r), _mm256_mul_ps(f, f));
            return _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(.25f), power),
                                                _mm256_set1_ps(1e-6f)));
        };
        for (int k = 0; k <= L / 2; ++k) {
            const V ar = load(a[k]), ai = load(b[k]);
            const V br = load(a[L - k]), bi = load(b[L - k]);
            const V x1 = add(ar, br), y1 = sub(ai, bi);
            const V x2 = sub(ar, br), y2 = add(ai, bi);
            const V xx = sub(mul(u[k], y2), mul(v[k], x2));
            const V yy = sub(mul(-v[k], y2), mul(u[k], x2));
            store(a[k], magnitude(add(x1, xx), add(y1, yy)));
            store(a[L - k], magnitude(sub(x1, xx), sub(y1, yy)));
        }
    }
#endif

    [[gnu::noinline]] int analyze(const float *x, int n, float *out, float gain, int first,
                                  int frames, float *__restrict pad,
                                  const float *const *independent = nullptr) const {
        alignas(64) float scaled[1024];
        for (int i = 0; i < 1024; i++)
            scaled[i] = window[i] * gain;
        alignas(64) float a[L + 1][B];
#if defined(AF_VECTOR_OPS) || defined(AF_SIMD4)
        auto b = reinterpret_cast<Row *>(pad);
        float *slots = pad + bins;
        const auto *offsets = independent ? separate : rev;
        const int imag = independent ? B : 2 * B;
#else
        auto b = reinterpret_cast<Row *>(pad + edge);
#endif
        auto &amp = a;
        auto &m = b;
        const float *silence = nullptr;
        int quiet = 0;
        for (int t = first; t < frames; t += B) {
            int count = std::min(B, frames - t);
            const int64_t off = int64_t(t) * hop - 512;
            const float *start = nullptr;
            if (independent) {
#if defined(AF_VECTOR_OPS) || defined(AF_SIMD4)
                transpose_frames(independent + t, count, slots, a, b);
#endif
            } else if (off >= 0 && off + edge <= n) {
                start = x + off;
            } else {
                const int span = (count - 1) * hop + 1024;
                reflect(x, n, pad, off, span);
                std::fill(pad + span, pad + edge, 0.f);
                start = pad;
            }
            if (start && silent_span(start, edge)) {
                quiet += count;
                if (silence) {
                    for (int i = 0; i < count; ++i)
                        std::copy_n(silence, mel_bins, out + (t + i) * mel_bins);
                    continue;
                }
                silence = out + t * mel_bins;
            }
#ifdef AF_VECTOR_OPS
            if (start)
#pragma GCC unroll 1
                for (int block = 0; block < 2 * hop; block += B) {
                    int i = block < hop ? block : block - hop, offset = block < hop ? 0 : B;
                    Vec rows[B];
                    if (offset == 0) {
#pragma GCC unroll 16
                        for (int j = 0; j < B; ++j)
                            rows[j] = load(start + hop * j + i);
                    } else {
#pragma GCC unroll 16
                        for (int j = 0; j < B; ++j)
                            rows[j] = j < extra ? load(start + hop * (B + j) + i) : Vec{};
                    }
                    transpose(rows);
#pragma GCC unroll 16
                    for (int j = 0; j < B; ++j)
                        store(slots + 2 * B * (i + j) + offset, rows[j]);
                }
            struct Value {
                Vec r, i;
            };
            auto get = [&](int k) -> Value { return {load(a[k]), load(b[k])}; };
            auto put = [&](int k, Value x) {
                store(a[k], x.r);
                store(b[k], x.i);
            };
            auto add = [](Value a, Value b) { return Value{a.r + b.r, a.i + b.i}; };
            auto sub = [](Value a, Value b) { return Value{a.r - b.r, a.i - b.i}; };
            auto ri = [](Value a) { return Value{a.i, -a.r}; };
            auto rot = [&](Value a, int k) {
                Vec x = broadcast(c[k]), y = broadcast(s[k]);
                return Value{x * a.r - y * a.i, x * a.i + y * a.r};
            };
            auto butterfly = [&](int k, int h, int j, Value &a0, Value &a1, Value &a2, Value &a3) {
                auto A = get(k), B = rot(get(k + 2 * h), 2 * h + j), C = rot(get(k + h), h + j),
                     D = rot(get(k + 3 * h), 3 * h + j);
                auto E = add(A, C), F = sub(A, C), G = add(B, D), H = ri(sub(B, D));
                a0 = add(E, G);
                a1 = add(F, H);
                a2 = sub(E, G);
                a3 = sub(F, H);
            };
            auto radix4 = [&](int i, int h) {
                for (int j = 0; j < h; j++) {
                    int k = i + j;
                    Value a0, a1, a2, a3;
                    butterfly(k, h, j, a0, a1, a2, a3);
                    put(k, a0);
                    put(k + h, a1);
                    put(k + 2 * h, a2);
                    put(k + 3 * h, a3);
                }
            };
            for (int st = 0; st < L; st += 128) {
                for (int k = st; k < st + 128; k += 8) {
                    auto windowed = [&](int i) {
                        Value x;
                        if (direct && independent)
                            x = get(i);
                        else {
                            const float *p = slots + offsets[i];
                            x = {load(p), load(p + imag)};
                        }
                        x.r *= scaled[2 * i];
                        x.i *= scaled[2 * i + 1];
                        __asm__("" : "+v"(x.r), "+v"(x.i));
                        return x;
                    };
                    auto four = [&](int i, Value &r0, Value &r1, Value &r2, Value &r3) {
                        Value A = windowed(i), B = windowed(i + 1), C = windowed(i + 2),
                              D = windowed(i + 3);
                        Value E = add(A, B), F = sub(A, B), G = add(C, D), H = ri(sub(C, D));
                        r0 = add(E, G);
                        r1 = add(F, H);
                        r2 = sub(E, G);
                        r3 = sub(F, H);
                    };
                    Value A, B, C, D, E, F, G, H;
                    four(k, A, B, C, D);
                    four(k + 4, E, F, G, H);
                    auto join = [&](int j, Value x, Value y) {
                        put(k + j, add(x, y));
                        put(k + 4 + j, sub(x, y));
                    };
                    join(0, A, E);
                    join(1, B, rot(F, 5));
                    join(2, C, ri(G));
                    join(3, D, rot(H, 7));
                }
                for (int h = 8; h < 128; h *= 4)
                    for (int i = st; i < st + 128; i += h * 4)
                        radix4(i, h);
            }
            auto magnitude = [&](int k, Value a0, Value a1) {
                auto x1 = a0.r + a1.r, y1 = a0.i - a1.i, x2 = a0.r - a1.r, y2 = a0.i + a1.i;
                auto xx = u[k] * y2 - v[k] * x2, yy = -v[k] * y2 - u[k] * x2;
                auto mag = [&](Vec r, Vec f) {
                    auto e = .25f * (r * r + f * f) + 1.e-6f;
                    return magnitude_sqrt(e);
                };
                store(a[k], mag(x1 + xx, y1 + yy));
                store(a[L - k], mag(x1 - xx, y1 - yy));
            };
            for (int i = 0; i <= 64; i++) {
                Value a0, a1, a2, a3, b0, b1, b2, b3;
                butterfly(i, 128, i, a0, a1, a2, a3);
                if (i == 0) {
                    magnitude(128, a1, a3);
                    magnitude(256, a2, a2);
                    continue;
                }
                butterfly(128 - i, 128, 128 - i, b0, b1, b2, b3);
                magnitude(i, a0, b3);
                magnitude(128 + i, a1, b2);
                magnitude(128 - i, b0, a3);
                magnitude(256 - i, b1, a2);
            }
#else
#ifdef AF_SIMD4
            if (start)
                for (int i = 0; i < hop; i += 4)
                    for (int j = 0; j < 2 * B; j += 4) {
                        Float4 row[4];
                        for (int l = 0; l < 4; l++)
                            row[l] =
                                j + l < B + extra ? load4(start + (j + l) * hop + i) : splat4(0.f);
                        transpose4(row);
                        for (int l = 0; l < 4; l++)
                            store4(slots + (i + l) * 2 * B + j, row[l]);
                    }
            for (int k = 0; k < L; k++) {
                auto p = slots + offsets[k];
                for (int j = 0; j < B; j += 4) {
                    store4(a[k] + j, mul4(load4(p + j), splat4(scaled[2 * k])));
                    store4(b[k] + j, mul4(load4(p + j + imag), splat4(scaled[2 * k + 1])));
                }
            }
#else
            for (int k = 0; k < L; k++) {
                int r = 2 * rev[k];
#pragma omp simd
                for (int j = 0; j < B; j++) {
                    const float *window_samples =
                        independent ? independent[t + std::min(j, count - 1)] : start + hop * j;
                    a[k][j] = window_samples[r] * scaled[r];
                    b[k][j] = window_samples[r + 1] * scaled[r + 1];
                }
            }
#endif
#if defined(_MSC_VER) && !defined(__clang__) && defined(__AVX2__) && !defined(AF_AVXVNNI)
            transform8(a, b);
#else
            for (int k = 0; k < L; k += 2)
                for (int l = 0; l < B; ++l) {
                    float r = a[k + 1][l], f = b[k + 1][l];
                    a[k + 1][l] = a[k][l] - r;
                    b[k + 1][l] = b[k][l] - f;
                    a[k][l] += r;
                    b[k][l] += f;
                }
            for (int h = 2; h < L; h *= 4)
                for (int i = 0; i < L; i += 4 * h)
                    for (int j = 0; j < h; ++j) {
                        int k = i + j;
                        float w = c[h + j], z = s[h + j];
                        float u0 = c[2 * h + j], v0 = s[2 * h + j];
                        float u1 = c[3 * h + j], v1 = s[3 * h + j];
#pragma omp simd
                        for (int l = 0; l < B; ++l) {
                            float ar = a[k][l], ai = b[k][l];
                            float br = a[k + h][l], bi = b[k + h][l];
                            float cr = a[k + 2 * h][l], ci = b[k + 2 * h][l];
                            float dr = a[k + 3 * h][l], di = b[k + 3 * h][l];
                            float r = w * br - z * bi, f = w * bi + z * br;
                            float x = w * dr - z * di, y = w * di + z * dr;
                            float r0 = u0 * (cr + x) - v0 * (ci + y);
                            float i0 = u0 * (ci + y) + v0 * (cr + x);
                            float r1 = u1 * (cr - x) - v1 * (ci - y);
                            float i1 = u1 * (ci - y) + v1 * (cr - x);
                            a[k][l] = (ar + r) + r0;
                            b[k][l] = (ai + f) + i0;
                            a[k + h][l] = (ar - r) + r1;
                            b[k + h][l] = (ai - f) + i1;
                            a[k + 2 * h][l] = (ar + r) - r0;
                            b[k + 2 * h][l] = (ai + f) - i0;
                            a[k + 3 * h][l] = (ar - r) - r1;
                            b[k + 3 * h][l] = (ai - f) - i1;
                        }
                    }
            std::copy_n(a[0], B, a[L]);
            std::copy_n(b[0], B, b[L]);
            for (int k = 0; k <= L / 2; k++) {
#pragma omp simd
                for (int j = 0; j < B; j++) {
                    float x1 = a[k][j] + a[L - k][j], y1 = b[k][j] - b[L - k][j],
                          x2 = a[k][j] - a[L - k][j], y2 = b[k][j] + b[L - k][j];
                    float xx = u[k] * y2 - v[k] * x2, yy = -v[k] * y2 - u[k] * x2;
                    float r = x1 + xx, f = y1 + yy;
                    amp[k][j] = std::sqrt(.25f * (r * r + f * f) + 1e-6f);
                    r = x1 - xx;
                    f = y1 - yy;
                    amp[L - k][j] = std::sqrt(.25f * (r * r + f * f) + 1e-6f);
                }
            }
#endif
#endif
#ifdef AF_WIDE
            for (int first = 0; first < mel_bins; first += 2) {
                __m512 sums[2] = {};
                int i = 0;
                int limit = bands[first].count;
#pragma GCC unroll 4
                for (int l = 1; l < 2; ++l)
                    limit = std::min<int>(limit, bands[first + l].count);
                for (; i < limit; ++i) {
#pragma GCC unroll 4
                    for (int l = 0; l < 2; ++l) {
                        const auto &band = bands[first + l];
                        sums[l] = _mm512_fmadd_ps(_mm512_set1_ps(weight[band.offset + i]),
                                                  _mm512_load_ps(amp[band.first + i]), sums[l]);
                    }
                }
#pragma GCC unroll 4
                for (int l = 0; l < 2; ++l) {
                    int k = first + l;
                    const auto &band = bands[k];
                    auto sum = sums[l];
                    for (int j = i; j < band.count; ++j)
                        sum = _mm512_fmadd_ps(_mm512_set1_ps(weight[band.offset + j]),
                                              _mm512_load_ps(amp[band.first + j]), sum);
                    const __m512 one = _mm512_set1_ps(1.f);
                    __m512i w = _mm512_castps_si512(_mm512_max_ps(sum, _mm512_set1_ps(1e-5f)));
                    __m512 e = _mm512_getexp_ps(_mm512_castsi512_ps(w));
                    __m512 x = _mm512_getmant_ps(_mm512_castsi512_ps(w), _MM_MANT_NORM_1_2,
                                                 _MM_MANT_SIGN_zero);
                    __m512 y = (x - one) * _mm512_rcp14_ps(x + one), z = y * y;
                    _mm512_store_ps(
                        m[k], e * .69314718056f +
                                  2.f * y *
                                      (one + z * (.3333333333f +
                                                  z * (.2f + z * (.14285714f + z * .1111111f)))));
                }
            }
#elif defined(AF_VECTOR_OPS)
            for (int k = 0; k < mel_bins; k++) {
                const auto &band = bands[k];
                Vec sum = {};
                int i = 0;
                for (; i < (band.count & ~3); i++) {
                    auto p = broadcast(weight[band.offset + i]) * load(amp[band.first + i]);
                    __asm__("" : "+v"(p));
                    sum += p;
                }
                for (; i < band.count; i++)
                    sum = _mm256_fmadd_ps(broadcast(weight[band.offset + i]),
                                          load(amp[band.first + i]), sum);

                const auto one = broadcast(1.f);
                auto w = _mm256_castps_si256(_mm256_max_ps(sum, broadcast(1e-5f)));
                auto exponent = _mm256_sub_epi32(_mm256_srli_epi32(w, 23), _mm256_set1_epi32(127));
                auto mantissa = _mm256_and_si256(w, _mm256_set1_epi32(0x7fffff));
                auto x = _mm256_castsi256_ps(_mm256_or_si256(mantissa, _mm256_castps_si256(one)));
                auto y = (x - one) / (x + one), z = y * y;
                auto poly = one + z * (.3333333333f + z * (.2f + z * (.14285714f + z * .1111111f)));
                store(m[k], _mm256_fmadd_ps(_mm256_cvtepi32_ps(exponent), broadcast(.69314718056f),
                                            2.f * y * poly));
            }
#else
            for (int k = 0; k < mel_bins; k++) {
                const Band &band = bands[k];
                float z[B] = {};
                for (int i = 0; i < band.count; i++)
                    for (int j = 0; j < B; j++)
                        z[j] += weight[band.offset + i] * amp[band.first + i][j];
#if defined(AF_SIMD4) && (defined(__GNUC__) || defined(__clang__))
                for (int j = 0; j < B; j += 4) {
                    auto f = load4(z + j);
#if defined(__SSE2__)
                    auto bits = _mm_castps_si128(_mm_max_ps(f, splat4(1e-5f)));
                    auto exp = _mm_cvtepi32_ps(
                        _mm_sub_epi32(_mm_srli_epi32(bits, 23), _mm_set1_epi32(127)));
                    auto x = _mm_castsi128_ps(_mm_or_si128(
                        _mm_and_si128(bits, _mm_set1_epi32(0x7fffff)), _mm_set1_epi32(0x3f800000)));
#else
                    auto bits = vreinterpretq_s32_f32(vmaxq_f32(f, splat4(1e-5f)));
                    auto exp = vcvtq_f32_s32(vsubq_s32(vshrq_n_s32(bits, 23), vdupq_n_s32(127)));
                    auto x = vreinterpretq_f32_s32(
                        vorrq_s32(vandq_s32(bits, vdupq_n_s32(0x7fffff)), vdupq_n_s32(0x3f800000)));
#endif
                    auto y = (x - 1.f) / (x + 1.f);
                    auto q = y * y;
                    store4(m[k] + j,
                           exp * .69314718056f +
                               2.f * y *
                                   (1.f + q * (.3333333333f +
                                               q * (.2f + q * (.14285714f + q * .1111111f)))));
                }
#else
#pragma omp simd
                for (int j = 0; j < B; j++)
                    m[k][j] = ln(std::max(z[j], 1e-5f));
#endif
            }
#endif
#ifdef AF_VECTOR_OPS
            for (int k = 0; k < mel_bins; k += B) {
                Vec rows[B];
#pragma GCC unroll 16
                for (int i = 0; i < B; i++)
                    rows[i] = load(m[k + i]);
                transpose(rows);
#pragma GCC unroll 16
                for (int j = 0; j < B; j++)
                    if (j < count)
                        store(out + (t + j) * mel_bins + k, rows[j]);
            }
#elif defined(AF_SIMD4)
            for (int k = 0; k < mel_bins; k += 4)
                for (int j = 0; j < count; j += 4) {
                    Float4 rows[4];
                    for (int i = 0; i < 4; i++)
                        rows[i] = load4(m[k + i] + j);
                    transpose4(rows);
                    for (int i = 0; i < 4 && j + i < count; i++)
                        store4(out + (t + j + i) * mel_bins + k, rows[i]);
                }
#else
            for (int j = 0; j < count; j++)
                for (int k = 0; k < mel_bins; k++)
                    out[(t + j) * mel_bins + k] = m[k][j];
#endif
        }
        return quiet;
    }
};

[[gnu::noinline]] static void apply_gain(const float *x, float *out, int n, float gain, bool clip) {
    int i = 0;
#if defined(AF_WIDE)
    const auto limit = _mm512_set1_ps(clip ? .16f : std::numeric_limits<float>::max());
    const auto g = _mm512_set1_ps(gain);
    for (; i < n; i += 16) {
        auto mask = __mmask16(n - i >= 16 ? 65535 : ((1u << (n - i)) - 1));
        auto v = _mm512_maskz_loadu_ps(mask, x + i) * g;
        _mm512_mask_storeu_ps(out + i, mask, _mm512_min_ps(limit, _mm512_max_ps(-limit, v)));
    }
#endif
    for (; i < n; ++i)
        out[i] = clip ? std::clamp(x[i] * gain, -.16f, .16f) : x[i] * gain;
}
inline float peak32(const float *x) {
#if defined(AF_WIDE)
    __m512 a = _mm512_abs_ps(_mm512_loadu_ps(x));
    __m512 b = _mm512_abs_ps(_mm512_loadu_ps(x + 16));
    float peak = _mm512_reduce_max_ps(_mm512_max_ps(a, b));
#else
    float peak = 0.f;
#pragma omp simd reduction(max : peak)
    for (int j = 0; j < 32; ++j)
        peak = std::max(peak, std::abs(x[j]));
#endif
    return peak;
}
}

#pragma once
#if defined(AF_WIDE)
#include <immintrin.h>

namespace astra::AF_TARGET {
[[gnu::noinline]] inline __m512 sum_groups8(const float *p) {
    auto four = [](const float *x, __m512 &a, __m512 &b, __m512 &c, __m512 &d) {
        __m512 v0 = _mm512_loadu_ps(x), v1 = _mm512_loadu_ps(x + 16);
        __m512 v2 = _mm512_loadu_ps(x + 32), v3 = _mm512_loadu_ps(x + 48);
        auto y0 = _mm512_unpacklo_ps(v0, v1), y1 = _mm512_unpackhi_ps(v0, v1);
        auto y2 = _mm512_unpacklo_ps(v2, v3), y3 = _mm512_unpackhi_ps(v2, v3);
        a = _mm512_shuffle_ps(y0, y2, 0x44);
        b = _mm512_shuffle_ps(y0, y2, 0xee);
        c = _mm512_shuffle_ps(y1, y3, 0x44);
        d = _mm512_shuffle_ps(y1, y3, 0xee);
    };
    __m512 a, b, c, d, e, f, g, h;
    four(p, a, b, c, d);
    four(p + 64, e, f, g, h);
    __m512 v0 = _mm512_shuffle_f32x4(a, e, 0x88), v4 = _mm512_shuffle_f32x4(a, e, 0xdd);
    __m512 v1 = _mm512_shuffle_f32x4(b, f, 0x88), v5 = _mm512_shuffle_f32x4(b, f, 0xdd);
    __m512 v2 = _mm512_shuffle_f32x4(c, g, 0x88), v6 = _mm512_shuffle_f32x4(c, g, 0xdd);
    __m512 v3 = _mm512_shuffle_f32x4(d, h, 0x88), v7 = _mm512_shuffle_f32x4(d, h, 0xdd);
    return _mm512_permutexvar_ps(
        _mm512_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15),
        v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7);
}
}
#endif

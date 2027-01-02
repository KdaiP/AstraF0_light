#include "signal_ops.h"
#include "kernels/spectrum.h"

namespace astra::AF_TARGET::signal {
#if defined(__AVX2__)
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("f16c")))
#endif
void convert_half(Audio input, size_t offset, int n, float scale, float *out) {
    const auto *p = static_cast<const uint16_t *>(input.data) + ptrdiff_t(offset) * input.step;
    const auto swap = _mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
    int i = 0;
#ifdef AF_WIDE
    if (input.step == 1) {
        for (; i + 16 <= n; i += 16) {
            auto packed = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + i));
            if (input.format & ASTRAF0_BYTESWAP)
                packed = _mm256_shuffle_epi8(packed, _mm256_broadcastsi128_si256(swap));
            auto v = _mm512_cvtph_ps(packed);
            if (scale > 1.f)
                v = _mm512_div_ps(v, _mm512_set1_ps(scale));
            _mm512_storeu_ps(out + i, v);
        }
    }
#endif
    for (; i + 8 + (input.step == 2) <= n; i += 8) {
        __m128i packed;
        if (input.step == 2) {
            auto xy = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 2 * i));
            auto x = _mm256_and_si256(xy, _mm256_set1_epi32(65535));
            packed = _mm_packus_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
        } else if (input.step == -1) {
            auto block = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p - i - 7));
            packed = _mm_shuffle_epi8(
                block, _mm_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1));
        } else if (input.step == 1) {
            packed = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + i));
        } else {
            auto at = [&](int j) { return p[ptrdiff_t(i + j) * input.step]; };
            packed = _mm_setr_epi16(at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7));
        }
        if (input.format & ASTRAF0_BYTESWAP)
            packed = _mm_shuffle_epi8(packed, swap);
        auto v = _mm256_cvtph_ps(packed);
        if (scale > 1.f)
            v = _mm256_div_ps(v, _mm256_set1_ps(scale));
        _mm256_storeu_ps(out + i, v);
    }
    if (i < n)
        input.gather(offset + i, n - i, scale, out + i);
}
#endif

const float *samples(Audio input, size_t offset, int n, float scale, Team &team,
                     float *__restrict out) {
    if (input.direct(scale))
        return static_cast<const float *>(input.data) + offset;

    team.ranges(n, 4096, [&](int first, int end, int) {
#if defined(__AVX2__)
        if (input.encoding() == Audio::F16 && has_f16c())
            return convert_half(input, offset + first, end - first, scale, out + first);
#endif
        if (input.step != 1 || input.needs_conversion()) {
            input.gather(offset + first, end - first, scale, out + first);
        } else if (input.format == Audio::S16) {
            const auto *p = static_cast<const int16_t *>(input.data) + offset;
            for (int i = first; i < end; i++)
                out[i] = p[i] * (1.f / 32768);
        } else if (input.format == Audio::S32) {
            const auto *p = static_cast<const int32_t *>(input.data) + offset;
            for (int i = first; i < end; i++)
                out[i] = float(p[i]) * (1.f / 2147483648.f);
        } else if (input.format == Audio::U8) {
            const auto *p = static_cast<const uint8_t *>(input.data) + offset;
            for (int i = first; i < end; i++)
                out[i] = (int(p[i]) - 128) * (1.f / 128);
        } else if (input.format == Audio::F64) {
            const auto *p = static_cast<const double *>(input.data) + offset;
            if (scale > 1.f) {
                for (int i = first; i < end; i++)
                    out[i] = float(p[i]) / scale;
            } else {
                for (int i = first; i < end; i++)
                    out[i] = float(p[i]);
            }
        } else {
            const auto *p = static_cast<const float *>(input.data) + offset;
            for (int i = first; i < end; i++)
                out[i] = p[i] / scale;
        }
    });
    return out;
}

template <class T> SignalPeak scan(const T *x, size_t n, uint32_t first) {
    uint32_t changes = 0, peak = 0;
#pragma omp simd reduction(| : changes) reduction(max : peak)
    for (size_t i = 0; i < n; i++) {
        auto word = bits(float(x[i]));
        peak = std::max(peak, word & 0x7fffffffu);
        changes |= word ^ first;
    }
    return {peak, changes};
}

SignalPeak scan_samples(Audio input, size_t start, size_t n, uint32_t first) {
    if (input.format == Audio::F32)
        return scan(static_cast<const float *>(input.data) + start, n, first);
    return scan(static_cast<const double *>(input.data) + start, n, first);
}

static const FFT &analyzer() {
    static const FFT fft;
    return fft;
}

int spectra(const float *x, int n, float *out, Team &team, float *scratch, int stride) {
    int zeros[Team::maximum] = {};
    team.ranges(frame_count(n), FFT::B, [&](int first, int end, int worker) {
        int slot = std::min(worker, first / FFT::B);
        zeros[worker] = analyzer().analyze(x, n, out, first, end, scratch + slot * stride);
    });
    int silent = 0;
    for (int count : zeros)
        silent += count;
    return silent;
}

void short_spectra(const ShortBatch &batch, const int *high, float *mel, float *reflected,
                   float *scratch) {
    static_assert(ShortBatch::max_frames * FFT::hop <= FFT::independent_floats);
    Team team;
    const float *frames[ShortBatch::wide_rows];
    for (int i = 0; i < batch.count; ++i) {
        const auto &clip = batch.clips[i];
        const int n = int(clip.input.size), m = high[i + 1] - high[i];
        const float *x = samples(clip.input, 0, n, clip.scale, team, scratch);
        const int span = (m - 1) * FFT::hop + 2 * FFT::L;
        FFT::reflect(x, n, reflected, -FFT::L, span);
        for (int j = 0; j < m; ++j)
            frames[high[i] + j] = reflected + j * FFT::hop;
        reflected += span;
    }
    analyzer().analyze(nullptr, 0, mel, 0, high[batch.count], scratch, frames);
}

}

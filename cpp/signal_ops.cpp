#include "signal_ops.h"
#include "kernels/peaks.h"
#include "kernels/echo.h"
#include "model/features.h"
#include "model/steady.h"
#include "model/background.h"
#include "model/cal.h"
#include "model/rival.h"
#include "model/voicing.h"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-unroll-loops")
#endif
#include "model/echo.h"
#include "model/verify.h"
#include "model/acoustic.h"
#include "model/residual.h"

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

[[gnu::noinline]] void convert(Audio input, size_t offset, int n, float scale, Team &team,
                               float *__restrict out) {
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
template <class Buffer>
const float *correct_bias(const float *x, int n, Team &team, const Buffer &buffer) {
    int count = std::min(n, 512);
    double mean = 0, power = 0;
    for (int i = 0; i < count; i++) {
        mean += x[i];
        power += x[i] * x[i];
    }
    if (mean * mean > .65 * count * power) {
        float *out = buffer();
        float bias = mean / count;
        team.ranges(n, 4096, [&](int first, int end, int) {
            for (int i = first; i < end; i++)
                out[i] = x[i] - bias;
        });
        return out;
    }

    return x;
}

const float *remove_bias(const float *x, int n, Team &team, float *buffer) {
    return correct_bias(x, n, team, [&] { return buffer; });
}

bool prepare(const float *&x, int n, float *pitch, float *confidence, Window &window, Team &team) {
    auto echo = detect_echo(x, n, team);
    if (echo.lag) {
        echo.cancel(x, window.audio(), n);
        x = window.pcm.get();
    }

    x = correct_bias(x, n, team, [&] { return window.audio(); });
    return stationary(x, n, pitch, confidence);
}

static const FFT &analyzer() {
    static const FFT fft;
    return fft;
}

int spectra(const float *x, int n, float *out, float *pcm, Team &team, float *scratch, int stride) {
    return features(analyzer(), x, n, out, pcm, team, scratch, stride);
}

void short_spectra(const ShortBatch &batch, const float *const *audio, const int *high,
                   float *reflected, float *mel, float *scratch, Team &team) {
    constexpr int rows = ShortBatch::rows;
    const int count = batch.count;
    const float *frames[rows];
    for (int i = 0; i < count; ++i) {
        const int n = int(batch.clips[i].input.size), m = high[i + 1] - high[i];
        auto x = lift(audio[i], n, scratch, true, team);
        const int span = (m - 1) * FFT::hop + 1024;
        FFT::reflect(x, n, reflected, -512, span);
        for (int j = 0; j < m; ++j)
            frames[high[i] + j] = reflected + j * FFT::hop;
        reflected += span;
    }
    analyzer().analyze(nullptr, 0, mel, 1.f, 0, high[count], scratch, frames);
}

int decode_peaks(const float *logits, const float *hz, float *f, float *c, float *l, int m,
                 bool reverse, int i, int active, int size) {
    int rivals = 0;
    for (int t = i; t < i + active; t++) {
        const float *p = logits + (t - i) * M;
        auto [k, top, off, sum, prob] = find_peak(p);
        int frame = reverse ? m - 1 - t : t;
        f[frame] = std::clamp(hz[k] * std::exp2(off / sum * .01648f), MinHz, MaxHz);
        c[frame] = prob;
        l[frame] = prob;
        l[2 * m + frame] = top;
        l[m + frame] = sum / (prob + 1.e-8f);
        float alt = 0.f;
        if (prob > 0.2f && prob < 0.8f && l[m + frame] < 3.85f)
            alt = rival_peak(p, k, top, hz, l + 4 * m + frame);
        l[3 * m + frame] = alt;
        rivals += alt > 0.f;
    }
    for (int t = i + active; t < i + size; t++) {
        const int frame = reverse ? m - 1 - t : t;
        const int prev = frame + (reverse ? active : -active);
        f[frame] = f[prev];
        c[frame] = c[prev];
        for (int j = 0; j < 4; j++)
            l[j * m + frame] = l[j * m + prev];
        if (l[3 * m + frame] > 0.f) {
            l[4 * m + frame] = l[4 * m + prev];
            ++rivals;
        }
    }
    return rivals;
}

Voicing classify(float *f, float *c, int m, bool reverse, float *h, float *l, Team &team) {
    float scene = Background::evidence(h, c, m, reverse, team);
    bool melodic = smooth_voicing(f, c, m, h, scene, l + 2 * m);
    calibrate(f, c, m, l, team);
    return {scene, melodic};
}

void refine(const float *x, int n, float *f, float *c, int m, int rivals, Voicing state, float *l) {
    auto [scene, melodic] = state;
    static_assert(D / 4 >= 5 + 4);
    auto a = l + 5 * m;
    Background::adjust(x, n, scene + 1.16f, f, c, m, a);
    if (melodic)
        stabilize(f, c, m);
    if (scene > -2.0f)
        recover_masked(x, n, f, c, m, l + m, a);
    if (rivals > 0.08f * m)
        resolve_duet(x, n, f, c, m, l, a);
    if (melodic || (rivals > .005f * m && scene > -4.5f))
        track_tuning(f, c, m, scene, melodic, l, a);
}

void correct(const float *x, int n, float *pitch, float *confidence, Team &team, float *scratch) {
    verify_register(x, n, pitch, confidence);
    check_diffuse_noise(x, n, pitch, confidence);
    refine_acoustic(x, n, pitch, confidence, team, scratch);
    correct_pitch(pitch, confidence, frame_count(n));
}

}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

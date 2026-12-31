#include "audio.h"
#include "parallel.h"
#include <algorithm>
#include <type_traits>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace astra {
namespace {
Audio forward(Audio input) {
    if (input.step < 0 && input.size > 1) {
        input.step = -input.step;
        input.data = static_cast<const unsigned char *>(input.data) -
                     (input.size - 1) * input.step * input.sample_bytes();
    }
    return input;
}

template <class F> bool any_difference(size_t n, const F &difference) {
    if (!n)
        return false;
    if (difference(0))
        return true;
    size_t i = 0;
    for (; i + 256 <= n; i += 256) {
        decltype(difference(0)) changed = 0;
        for (size_t j = 0; j < 256; ++j)
            changed |= difference(i + j);
        if (changed)
            return true;
    }
    for (; i < n; ++i)
        if (difference(i))
            return true;
    return false;
}

struct Half {
    uint16_t word;
    operator float() const {
        uint32_t mag = word & 0x7fff;
        uint32_t sign = uint32_t(word & 0x8000) << 16;
        if (mag < 1024)
            return float(mag) * (sign ? -0x1p-24f : 0x1p-24f);
        uint32_t v = sign | ((mag << 13) + (mag < 0x7c00 ? 0x38000000u : 0x70000000u));
        float f;
        std::memcpy(&f, &v, sizeof f);
        return f;
    }
};

template <class T, bool Swap>
void gather_samples(const unsigned char *src, ptrdiff_t step, int n, float scale,
                    float *__restrict dst) {
    auto sample = [&](int i) {
        T v;
        std::memcpy(&v, src + ptrdiff_t(i) * step * ptrdiff_t(sizeof(T)), sizeof(T));
        if constexpr (Swap) {
            auto bytes = reinterpret_cast<unsigned char *>(&v);
            std::reverse(bytes, bytes + sizeof(T));
        }
        if constexpr (std::is_integral_v<T>) {
            constexpr float gain = 1.f / float(uint64_t(1) << (8 * sizeof(T) - 1));
            if constexpr (std::is_unsigned_v<T>)
                return float(v) * gain - 1.f;
            return float(v) * gain;
        }
        return float(v);
    };
    if constexpr (!std::is_integral_v<T>) {
        if (scale > 1.f) {
            for (int i = 0; i < n; ++i)
                dst[i] = sample(i) / scale;
            return;
        }
    }
    for (int i = 0; i < n; ++i)
        dst[i] = sample(i);
}
}

void Audio::gather(size_t offset, int n, float scale, float *dst) const {
    auto read = [&](auto tag) {
        using T = decltype(tag);
        auto p = static_cast<const unsigned char *>(data) +
                 ptrdiff_t(offset) * step * ptrdiff_t(sizeof(T));
        if (format & ASTRAF0_BYTESWAP)
            gather_samples<T, true>(p, step, n, scale, dst);
        else if (step == 1)
            gather_samples<T, false>(p, 1, n, scale, dst);
        else if (step == 2)
            gather_samples<T, false>(p, 2, n, scale, dst);
        else
            gather_samples<T, false>(p, step, n, scale, dst);
    };
    switch (encoding()) {
    case F32:
        return read(float{});
    case F64:
        return read(double{});
    case S16:
        return read(int16_t{});
    case S32:
        return read(int32_t{});
    case U8:
        return read(uint8_t{});
    case F16:
        return read(Half{});
    case S8:
        return read(int8_t{});
    case U16:
        return read(uint16_t{});
    case U32:
        return read(uint32_t{});
    case S64:
        return read(int64_t{});
    case U64:
        return read(uint64_t{});
    }
}

bool Audio::same(size_t a, Audio other, size_t b, size_t count) const {
    if (format != other.format)
        return false;
    const auto *p = static_cast<const unsigned char *>(data);
    const auto *q = static_cast<const unsigned char *>(other.data);
    const size_t bytes = sample_bytes();
    const bool same_stride = step == other.step;
    if (!count || (same_stride && p == q && a == b))
        return true;
    if (same_stride && !step)
        return !std::memcmp(p, q, bytes);
    if (same_stride && step == 1)
        return !std::memcmp(p + a * bytes, q + b * bytes, count * bytes);
    if (same_stride && step == -1)
        return !std::memcmp(p - (a + count - 1) * bytes, q - (b + count - 1) * bytes,
                            count * bytes);
    const ptrdiff_t stride = step * ptrdiff_t(bytes);
    const ptrdiff_t other_stride = other.step * ptrdiff_t(bytes);
    const auto *left = p + ptrdiff_t(a) * stride, *right = q + ptrdiff_t(b) * other_stride;
    auto mid = ptrdiff_t(count / 2);
    if (std::memcmp(left, right, bytes) ||
        std::memcmp(left + mid * stride, right + mid * other_stride, bytes))
        return false;
    auto match = [&](auto word) {
        if (same_stride && (step == 2 || step == -2)) {
            auto begin = step > 0 ? 0 : ptrdiff_t(count - 1) * stride;
            return !any_difference(count, [&](size_t i) {
                decltype(word) x, y;
                auto offset = begin + ptrdiff_t(i * 2 * sizeof(word));
                std::memcpy(&x, left + offset, sizeof(x));
                std::memcpy(&y, right + offset, sizeof(y));
                return decltype(word)(x ^ y);
            });
        }
        for (size_t i = 0; i < count; ++i) {
            if (std::memcmp(left + ptrdiff_t(i) * stride, right + ptrdiff_t(i) * other_stride,
                            sizeof(word)))
                return false;
        }
        return true;
    };
    switch (bytes) {
    case 1:
        return match(uint8_t{});
    case 2:
        return match(uint16_t{});
    case 4:
        return match(uint32_t{});
    default:
        return match(uint64_t{});
    }
}

bool Audio::pcm_signal() const {
    if (size < 2)
        return false;
    if (format == S32) {
        auto p = static_cast<const int32_t *>(data);
        auto at = [&](size_t i) { return p[ptrdiff_t(i) * step]; };
        if (step == 1 && p[0] == at(size - 1) && p[0] == at(size / 2) && same(0, 1, size - 1))
            return false;
        auto scan = [&](auto different) {
            if (different(at(size / 2)) || different(at(size - 1)))
                return true;
            if (step == 1)
                return any_difference(size - 1, [&](size_t i) { return different(p[i + 1]); });
            if (step == 2)
                return any_difference(size - 1,
                                      [&](size_t i) { return different(p[2 * (i + 1)]); });
            return any_difference(size - 1, [&](size_t i) { return different(at(i + 1)); });
        };
        if (p[0] >= -2 && p[0] <= 2)
            return scan([](int32_t v) { return uint32_t(uint32_t(v) + 2u > 4u); });
        const uint32_t first = bits(float(p[0]));
        return scan([&](int32_t v) { return bits(float(v)) ^ first; });
    }
    if (format != S16 && format != U8) {
        float sample;
        gather(0, 1, 1.f, &sample);
        const uint32_t first = bits(sample);
        const bool quiet = (first & 0x7fffffffu) < bits(1e-9f);
        auto different = [&](float v) {
            uint32_t word = bits(v);
            return quiet ? (word & 0x7fffffffu) >= bits(1e-9f) : word != first;
        };
        gather(size / 2, 1, 1.f, &sample);
        if (different(sample))
            return true;
        if (step == 1 && same(0, 1, size - 1))
            return false;
        alignas(64) float block[256];
        for (size_t start = 1; start < size;) {
            int count = int(std::min<size_t>(size - start, 256));
            gather(start, count, 1.f, block);
            for (int i = 0; i < count; ++i)
                if (different(block[i]))
                    return true;
            start += count;
        }
        return false;
    }
    if (step == 2) {
        auto changed = [&](const auto *p) {
            return any_difference(size - 1, [&](size_t i) { return p[2 * (i + 1)] ^ p[0]; });
        };
        return format == S16 ? changed(static_cast<const int16_t *>(data))
                             : changed(static_cast<const uint8_t *>(data));
    }
    return !same(0, 1, size - 1);
}

namespace {
template <class T> bool constant(const T *x, size_t n) {
    return !std::memcmp(x, x + n / 2, sizeof(T)) && !std::memcmp(x, x + n - 1, sizeof(T)) &&
           !std::memcmp(x, x + n / 4, sizeof(T)) && !std::memcmp(x, x + 1, (n - 1) * sizeof(T));
}

template <bool Stereo, class T>
[[gnu::noinline]] SignalPeak scan_view(const T *p, size_t length, ptrdiff_t step, uint32_t first) {
    const ptrdiff_t stride = Stereo ? 2 : step;
    uint32_t changes = 0, peak = 0;
    for (size_t i = 0; i < length; ++i) {
        uint32_t word = bits(float(p[ptrdiff_t(i) * stride]));
        peak = std::max(peak, word & 0x7fffffffu);
        changes |= word ^ first;
    }
    return SignalPeak{peak, changes};
}

template <bool Swap>
SignalPeak scan_half(const uint16_t *p, size_t n, ptrdiff_t step, uint16_t first) {
    uint16_t peak = 0, changes = 0;
    size_t i = 0;
#if defined(__SSE2__) || defined(_M_X64)
    if (step == 1 || step == 2) {
        __m128i high = _mm_setzero_si128(), diff = high;
        const auto initial = _mm_set1_epi16(first);
        for (; i + 8 + (step == 2) <= n; i += 8) {
            auto src = p + i * step;
            auto w = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src));
            if (step == 2) {
                auto v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + 8));
                auto even = [](__m128i x) { return _mm_srai_epi32(_mm_slli_epi32(x, 16), 16); };
                w = _mm_packs_epi32(even(w), even(v));
            }
            diff = _mm_or_si128(diff, _mm_xor_si128(w, initial));
            if constexpr (Swap)
                w = _mm_or_si128(_mm_slli_epi16(w, 8), _mm_srli_epi16(w, 8));
            high = _mm_max_epi16(high, _mm_and_si128(w, _mm_set1_epi16(0x7fff)));
        }
        changes = _mm_movemask_epi8(_mm_cmpeq_epi8(diff, _mm_setzero_si128())) != 0xffff;
        high = _mm_max_epi16(high, _mm_srli_si128(high, 8));
        high = _mm_max_epi16(high, _mm_srli_si128(high, 4));
        high = _mm_max_epi16(high, _mm_srli_si128(high, 2));
        peak = uint16_t(_mm_cvtsi128_si32(high));
    }
#endif
    for (; i < n; ++i) {
        uint16_t w = p[ptrdiff_t(i) * step];
        changes |= w ^ first;
        if constexpr (Swap)
            w = uint16_t((w << 8) | (w >> 8));
        peak = std::max(peak, uint16_t(w & 0x7fff));
    }
    return {bits(float(Half{peak})), changes};
}

[[gnu::noinline]] SignalPeak scan_converted(PeakScan *contiguous, Audio input, size_t start,
                                            size_t length, uint32_t first) {
    constexpr size_t block = 1024;
    alignas(64) float tmp[block];
    SignalPeak result{};
    while (length) {
        auto n = std::min(block, length);
        input.gather(start, int(n), 1.f, tmp);
        auto part = contiguous({tmp, n, Audio::F32}, 0, n, first);
        result.value = std::max(result.value, part.value);
        result.changes |= part.changes;
        start += n;
        length -= n;
    }
    return result;
}

uint32_t magnitude(PeakScan *contiguous, Audio input, Team *team) {
    size_t n = input.size;
    if (!n)
        return 0;
    float sample;
    input.gather(0, 1, 1.f, &sample);
    const uint32_t first = bits(sample);
    auto scan = [&](size_t start, size_t length) {
        if (input.encoding() == Audio::F16) {
            auto p = static_cast<const uint16_t *>(input.data);
            auto src = p + ptrdiff_t(start) * input.step;
            if (input.format & ASTRAF0_BYTESWAP)
                return scan_half<true>(src, length, input.step, p[0]);
            return scan_half<false>(src, length, input.step, p[0]);
        }
        if (input.needs_conversion())
            return scan_converted(contiguous, input, start, length, first);
        if (input.step == 1)
            return contiguous(input, start, length, first);
        auto read = [&](const auto *p) {
            p += ptrdiff_t(start) * input.step;
            return input.step == 2 ? scan_view<true>(p, length, 2, first)
                                   : scan_view<false>(p, length, input.step, first);
        };
        return input.format == Audio::F32 ? read(static_cast<const float *>(input.data))
                                          : read(static_cast<const double *>(input.data));
    };
    SignalPeak result{};
    if (!team || team->size() == 1) {
        result = scan(0, n);
    } else {
        SignalPeak parts[Team::maximum];
        const size_t step = n / team->size();
        team->ranges(team->size(), 1, [&](int i, int, int) {
            size_t start = i * step;
            parts[i] = scan(start, i + 1 == team->size() ? n - start : step);
        });
        for (int i = 0; i < team->size(); ++i) {
            result.value = std::max(result.value, parts[i].value);
            result.changes |= parts[i].changes;
        }
    }
    return result.changes || result.value >= 0x7f800000 ? result.value : 0;
}

}

Normalization measure_peak(Audio input, PeakScan *scan, Team *team) {
    uint32_t peak = magnitude(scan, forward(input), team);
    if (peak >= 0x7f800000)
        return {SignalState::Invalid};
    if (input.size < min_samples || peak < bits(1e-9f))
        return {SignalState::Silent};
    float scale;
    std::memcpy(&scale, &peak, sizeof(scale));
    return {SignalState::Ready, scale};
}

Normalization inspect(Audio input, PeakScan *scan, int parallel_min) {
    const auto n = input.size;
    if (!n)
        return {SignalState::Silent};
    const Audio x = forward(input);
    if (x.integer_pcm()) {
        if (!x.step || n < min_samples || !x.pcm_signal())
            return {SignalState::Silent};
        return {SignalState::Ready};
    }

    const bool contiguous = x.step == 1 && n >= 4096;
    if (!x.step ||
        (contiguous && x.format == Audio::F32 && constant(static_cast<const float *>(x.data), n)) ||
        (contiguous && x.format == Audio::F64 &&
         constant(static_cast<const double *>(x.data), n))) {
        float first;
        x.gather(0, 1, 1.f, &first);
        return {(bits(first) & 0x7fffffffu) >= 0x7f800000 ? SignalState::Invalid
                                                          : SignalState::Silent};
    }
    if (n < size_t(parallel_min))
        return measure_peak(x, scan, nullptr);
    return {SignalState::Pending};
}
}

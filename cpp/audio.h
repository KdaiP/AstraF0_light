#pragma once
#include "astraf0_light.h"
#include "timing.h"
#include <cstdint>
#include <cstring>

namespace astra {
class Team;

struct Audio {
    enum Format {
        F32 = ASTRAF0_F32,
        F64 = ASTRAF0_F64,
        S16 = ASTRAF0_S16,
        S32 = ASTRAF0_S32,
        U8 = ASTRAF0_U8,
        F16 = ASTRAF0_F16,
        S8 = ASTRAF0_S8,
        U16 = ASTRAF0_U16,
        U32 = ASTRAF0_U32,
        S64 = ASTRAF0_S64,
        U64 = ASTRAF0_U64
    };
    const void *data;
    size_t size;
    int format;
    ptrdiff_t step = 1;

    bool integer_pcm() const { return encoding() >= S16 && encoding() != F16; }
    bool direct(float scale) const { return format == F32 && step == 1 && scale <= 1.f; }
    bool needs_conversion() const { return format > U8; }
    int encoding() const { return format & ~ASTRAF0_BYTESWAP; }
    size_t sample_bytes() const {
        constexpr size_t widths[] = {4, 8, 2, 4, 1, 2, 1, 2, 4, 8, 8};
        static_assert(sizeof(widths) / sizeof(*widths) == U64 + 1);
        return widths[encoding()];
    }
    bool pcm_signal() const;
    bool same(size_t a, size_t b, size_t count) const { return same(a, *this, b, count); }
    bool same(size_t a, Audio other, size_t b, size_t count) const;
    void gather(size_t offset, int n, float scale, float *dst) const;
};

inline Audio view(const astraf0_clip &clip) {
    return {clip.audio, clip.n, clip.format, clip.step};
}

inline uint32_t bits(float v) {
    uint32_t word;
    std::memcpy(&word, &v, sizeof word);
    return word;
}

struct SignalPeak {
    uint32_t value, changes;
};

using PeakScan = SignalPeak(Audio, size_t, size_t, uint32_t);

enum class SignalState { Pending, Silent, Invalid, Ready };
struct Normalization {
    SignalState state;
    float scale = 1.f;
};

Normalization inspect(Audio input, PeakScan *scan, int parallel_min);
Normalization measure_peak(Audio input, PeakScan *scan, Team *team);
}

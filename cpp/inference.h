#pragma once
#include "backend.h"
#include "parallel.h"

#include <cstdint>
#include <memory>
#if defined(__SSE2__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace astra {
struct FlushSubnormals {
#if defined(__SSE2__) || defined(_M_X64)
    unsigned saved = _mm_getcsr();
    FlushSubnormals() { _mm_setcsr(saved | 0x8040); }
    ~FlushSubnormals() { _mm_setcsr(saved); }
#endif
};

class Workspace {
    std::unique_ptr<float[]> storage;
    int capacity = 0;

  public:
    float *reserve(int size) {
        if (size > capacity) {
            storage.reset();
            capacity = 0;
            storage.reset(new float[size + 15]);
            capacity = size;
        }
        auto pad = (-reinterpret_cast<uintptr_t>(storage.get()) & 63) / sizeof(float);
        return storage.get() + pad;
    }
};

struct ShortBatch {
    static constexpr int max_clips = 16, max_frames = Backend::max_pack_frames;
    static constexpr int rows = 32, wide_rows = 128;
    static_assert(wide_rows >= 2 * max_frames);
    struct Clip {
        Audio input;
        float scale;
        float *hz, *confidence;
    } clips[max_clips];
    int count = 0;
    using Run = void(const ShortBatch &, float, Workspace &);
    Run *run = nullptr;
};

struct BatchWorker {
    int threads = 1;
    Workspace work;
    ShortBatch *pending = nullptr;
};

struct FrameTrim {
    int left = 0, right = 0;
    FrameTrim expand(int radius) const {
        return {std::max(0, left - radius), std::max(0, right - radius)};
    }
    int size(int n) const { return n - left - right; }
};

struct Window {
    int limit, threads;
    bool warm;
    Workspace &work;
    FrameTrim trim{};
};

inline void apply_threshold(float *hz, const float *confidence, size_t frames, float threshold) {
    if (threshold >= 0)
        for (size_t i = 0; i < frames; ++i)
            if (confidence[i] <= threshold)
                hz[i] = 0.f;
}

struct Operations {
    int cold, warm, parallel_min;
    Team::Entry worker;
    PeakScan *scan;
    void (*segment)(Window &, Team &, Audio, size_t, int, float, float *, float *);
    ShortBatch::Run *packed;
};

int infer(const Operations &ops, Audio input, float threshold, float *hz, float *confidence,
          BatchWorker *batch);
}

#pragma once
#include "audio.h"
#include <memory>

namespace astra {
struct WindowSpan {
    size_t left;
    int length;
    size_t skip, frames;
};

struct Windows {
    explicit Windows(size_t samples)
        : samples(samples), count(samples ? (samples - 1) / chunk_samples + 1 : 1) {}

    size_t samples, count;
    size_t operator[](size_t job) const { return indices ? indices[job] : job; }
    WindowSpan span(size_t job) const;
    void group_repeats(Audio input);

    size_t split(int slots, bool batch) const;
    int share(int index, int workers, int slots) const;

  private:
    size_t tail() const { return samples ? (samples - 1) % chunk_samples + 1 : 0; }
    std::unique_ptr<size_t[]> indices;
};
}

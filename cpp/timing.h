#pragma once
#include <cstddef>

namespace astra {
constexpr int sample_rate = 16000;
constexpr int hop_length = 160;
constexpr int min_samples = 32;
constexpr int parallel_scan_samples = 19200;
constexpr size_t chunk_samples = 20 * sample_rate, context_samples = sample_rate;
static_assert(chunk_samples % hop_length == 0 && context_samples % hop_length == 0);

template <class T> constexpr T frame_count(T samples) {
    return samples / hop_length + 1;
}
}

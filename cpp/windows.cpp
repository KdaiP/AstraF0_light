#include "audio_windows.h"
#include "scheduling.h"
#include <algorithm>

namespace astra {
namespace {
constexpr size_t chunk = chunk_samples, context = context_samples;
}

WindowSpan Windows::span(size_t job) const {
    const size_t start = (*this)[job] * chunk;
    const size_t end = std::min(samples, start + chunk);
    const size_t left = start ? start - context : 0;
    const int length = int(std::min(samples, end + context) - left);
    return {left, length, (start - left) / hop_length,
            (end - start) / hop_length + (end == samples)};
}

void Windows::group_repeats(Audio input) {
    const size_t total = count;
    for (size_t i = 2; i < total; ++i) {
        const size_t start = i * chunk - context;
        if (input.size - i * chunk >= chunk + context &&
            input.same(start, start - chunk, chunk + 2 * context)) {
            if (!indices) {
                indices.reset(new size_t[total + 1]);
                for (size_t j = 0; j < i; ++j)
                    indices[j] = j;
                count = i;
            }
        } else if (indices) {
            indices[count++] = i;
        }
    }
    if (indices)
        indices[count] = total;
}

int Windows::share(int index, int workers, int slots) const {
    if (workers == 1)
        return slots;
    const size_t last = tail() + context;
    const size_t full = chunk + 2 * context;
    const size_t total = (workers - 1) * full + last;
    int reserve = int((last * slots + total - 1) / total);
    int each = (slots - reserve) / (workers - 1);
    if (each <= slots / workers)
        return slots / workers;
    return index == workers - 1 ? slots - each * (workers - 1) : each;
}

size_t Windows::split(int slots) const {
    if (count > size_t(slots)) {
        const size_t remaining = count % slots;
        if (2 * remaining <= size_t(slots) &&
            (remaining > 1 || (remaining == 1 && tail() >= chunk / 4)))
            return count - remaining;
        return count;
    }

    const double fraction = double(tail() + context) / (chunk + 2 * context);
    return split_wave(int(count), slots, [&](int n) {
        if (n == 1)
            return fraction / slots;
        int each = share(0, n, slots);
        return std::max(1. / each, fraction / share(n - 1, n, slots));
    });
}
}

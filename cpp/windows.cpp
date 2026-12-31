#include "audio_windows.h"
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

size_t Windows::split(int slots, bool batch) const {
    const size_t last = tail();
    const size_t remaining = count % slots;
    const bool split = count > size_t(slots) && 2 * remaining <= size_t(slots) &&
                       (remaining > 1 || (remaining == 1 && last >= chunk / 4));
    size_t cut = split ? count - remaining : count;
    if (batch && count > 1 && count <= size_t(slots)) {
        int full = int(count) - 1;
        int each = slots / full;
        int parallel = share(0, full + 1, slots);
        if (each > parallel && last + context < (chunk + context) * 3 / 5)
            cut = full;
    }
    return cut;
}
}

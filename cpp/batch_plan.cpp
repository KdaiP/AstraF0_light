#include "batch_plan.h"
#include "inference.h"
#include "scheduling.h"
#include <algorithm>
#include <cstring>
#include <memory>

namespace astra::batch {
namespace {
size_t estimate(Audio x) {
    if (!x.step)
        return 0;
    if (x.size >= sample_rate) {
        auto p = static_cast<const unsigned char *>(x.data);
        size_t width = x.sample_bytes();
        auto same = [&](size_t i) {
            return !std::memcmp(p, p + ptrdiff_t(i) * x.step * ptrdiff_t(width), width);
        };
        if (same(x.size / 2) && same(x.size - 1) && same(x.size / 4) && same(x.size / 8) &&
            same(x.size / 16) && same(x.size - x.size / 4))
            return x.size / 64;
    }
    return x.size;
}

uint64_t sample_key(Audio x) {
    auto p = static_cast<const unsigned char *>(x.data);
    const auto width = x.sample_bytes();
    const auto stride = x.step * ptrdiff_t(width);
    uint64_t key = x.size;
    for (auto i : {size_t(0), x.size / 4, x.size / 2, x.size - x.size / 4, x.size - 1}) {
        uint64_t sample = 0;
        std::memcpy(&sample, p + ptrdiff_t(i) * stride, width);
        key = (key ^ sample) * 1099511628211ULL;
    }
    return key;
}

class ClipIndex {
    struct Candidate {
        uint64_t key;
        size_t index;
    };
    static constexpr size_t local_size = 16, max_entries = 4096;
    Candidate local[local_size];
    const size_t entries;
    std::unique_ptr<Candidate[]> heap;
    Candidate *const table;

  public:
    explicit ClipIndex(size_t count)
        : entries(std::clamp(count + count / 2, local_size, max_entries)),
          heap(entries > local_size ? new Candidate[entries] : nullptr),
          table(heap ? heap.get() : local) {
        for (size_t i = 0; i < entries; ++i)
            table[i].index = SIZE_MAX;
    }

    ClipIndex(const ClipIndex &) = delete;
    ClipIndex &operator=(const ClipIndex &) = delete;

    size_t find_or_insert(const astraf0_clip *clips, size_t i) {
        const auto input = view(clips[i]);
        if (input.size < min_samples || !input.step)
            return i;
        const uint64_t key = sample_key(input);
        size_t pos = (key ^ (key >> 32)) % entries;
        for (int probe = 0; probe < 7 && table[pos].index != SIZE_MAX && table[pos].key != key;
             ++probe)
            if (++pos == entries)
                pos = 0;
        Candidate &entry = table[pos];
        if (entry.index != SIZE_MAX && entry.key == key) {
            const auto previous = view(clips[entry.index]);
            if (input.size == previous.size && input.same(0, previous, 0, input.size))
                return entry.index;
        }
        entry = {key, i};
        return i;
    }
};
}

Batch::Batch(const astraf0_clip *clips, size_t count) : clips(clips) {
    ClipIndex seen(count);
    jobs.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const auto original = seen.find_or_insert(clips, i);
        if (original != i) {
            copies.emplace_back(original, i);
            continue;
        }
        const auto input = view(clips[i]);
        jobs.push_back({i, estimate(input)});
        longest = std::max(longest, input.step ? input.size : 0);
        total += jobs.back().cost();
    }
}

void Batch::restore() const {
    for (auto [from, to] : copies) {
        auto frames = frame_count(clips[from].n);
        std::copy_n(clips[from].hz, frames, clips[to].hz);
        std::copy_n(clips[from].confidence, frames, clips[to].confidence);
    }
}

int Batch::cold(int count) const {
    if (longest < min_samples)
        return 1;
    if (longest < sample_rate)
        return int(std::min(double(count), 1. + total / 12288));
    return std::min(Team::maximum, count * 3);
}

int Batch::warm(int count) const {
    if (longest < min_samples)
        return 1;
    if (longest < 4096)
        return std::min(count, Team::maximum);
    if (total < 32 * sample_rate)
        return Team::maximum;
    if (total < Team::batch_maximum * sample_rate)
        return Team::batch_default;
    return int(std::clamp<size_t>(jobs.size() * 2 / 3, Team::batch_default, Team::batch_maximum));
}

void Batch::prefer_short_first() {
    if (jobs.front().samples <= chunk_samples)
        return;
    auto first = jobs.begin();
    auto shortest =
        std::min_element(first, jobs.end(), [](Job a, Job b) { return a.samples < b.samples; });
    if (shortest->samples <= first->samples / 2)
        std::rotate(first, shortest, shortest + 1);
}

Schedule schedule(Batch &batch, size_t begin, int slots, int pack_frames) {
    const size_t count = batch.jobs.size();
    const size_t left = count - begin;
    Schedule result{begin, count, slots};
    if (slots < 2 || left < 2)
        return result;
    auto first = batch.jobs.begin() + begin;
    auto last = batch.jobs.end();
    auto [smallest, biggest] =
        std::minmax_element(first, last, [](Job a, Job b) { return a.samples < b.samples; });
    const Job largest = *biggest;

    const bool small_team = slots <= 8 && pack_frames < ShortBatch::max_frames;
    const bool even = smallest->samples == largest.samples ||
                      (small_team && left > size_t(slots) &&
                       smallest->samples >= largest.samples - largest.samples / 10);
    if (even && smallest->samples >= (small_team ? sample_rate / 2 : sample_rate) &&
        left <= 4 * size_t(slots)) {
        const size_t tail = left % slots;
        if (left <= size_t(slots)) {
            int jobs = int(left);
            if (smallest->samples >= 2 * sample_rate && slots % jobs) {
                int cut = split_wave(jobs, slots, [&](int n) {
                    return 1. / std::min(Team::maximum, slots / n);
                });
                if (cut < jobs) {
                    result.begin += cut;
                    result.lead_share = std::min(Team::maximum, slots / cut);
                    batch.total -= cut * largest.cost();
                    jobs -= cut;
                }
            }
            result.threads -= slots % jobs;
        } else if (tail && 2 * tail <= size_t(slots)) {
            result.end -= tail;
            const int cap = largest.samples < sample_rate ? 4 : Team::maximum;
            result.tail_share = std::min(cap, slots / int(tail));
        }
        return result;
    }

    if (largest.samples < sample_rate)
        return result;
    auto large = [&](Job job) { return job.samples == largest.samples; };
    const size_t peers = std::count_if(first, last, large);
    if (peers == left || slots % peers != 0)
        return result;
    const int share = int(slots / peers);
    const size_t windows = (largest.samples - 1) / chunk_samples + 1;
    const double rest = batch.total - peers * largest.cost();
    bool paired = share == 2 && rest * 4 < largest.cost();
    bool multichunk = peers == 1 && slots <= Team::maximum && windows > 1 &&
                      (windows >= size_t(slots) || slots % windows == 0) &&
                      rest * slots < largest.cost();
    if (paired || multichunk) {
        std::stable_partition(first, last, large);
        result.begin += peers;
        result.lead_share = share;
        batch.total = rest;
    }
    return result;
}

size_t Plan::start(size_t pos) const {
    if (pos <= singles)
        return pos;
    size_t index = pos - singles;
    if (ends.empty())
        return singles + index * group;
    return index <= ends.size() ? ends[index - 1] : SIZE_MAX;
}

void Plan::pack(const Batch &batch, size_t count, size_t longest, size_t frames, size_t available,
                bool wide) {
    const size_t rows = wide ? ShortBatch::wide_rows : ShortBatch::rows;
    constexpr size_t clips = ShortBatch::max_clips;
    const size_t max_rows = frame_count(longest);
    const size_t capacity = std::min(clips, rows / max_rows);
    if (wide && frames == count * max_rows) {
        auto tiles = [](size_t n) { return (n + Backend::wide_block - 1) / Backend::wide_block; };
        size_t best = SIZE_MAX;
        const size_t per_worker = (count + available - 1) / available;
        for (size_t n = 2; n <= std::min(capacity, per_worker); ++n) {
            const size_t rounds = (per_worker + n - 1) / n;
            const size_t cost = rounds * (tiles(n * max_rows) + tiles(n * ((max_rows + 3) / 4)));
            if (cost <= best) {
                best = cost;
                group = n;
            }
        }
        return;
    }
    size_t waves = (count - 1) / (available * capacity) + 1;
    if (wide && frames * 2 < count * max_rows)
        waves = std::max((count - 1) / (available * clips), (frames - 1) / (available * rows)) + 1;
    group = (count - 1) / (waves * available) + 1;
    if (group <= capacity)
        return;

    ends.reserve(waves * available);
    size_t used = 0, first = singles;
    for (size_t i = singles; i < batch.jobs.size(); ++i) {
        size_t n = frame_count(batch.clips[batch.jobs[i].index].n);
        if (i - first == group || used + n > rows) {
            ends.push_back(i);
            first = i;
            used = 0;
        }
        used += n;
    }
    ends.push_back(batch.jobs.size());
}

Plan::Plan(size_t end, int count, int share) : singles(end), workers(count) {
    std::fill_n(shares, workers, share);
}

Plan::Plan(Batch &batch, size_t begin, int available, int pack_frames) {
    const bool wide = pack_frames == ShortBatch::max_frames;
    const int limit = available > Team::maximum / 2 ? std::min(Backend::wide_block, pack_frames)
                                                    : pack_frames;
    const size_t pack_limit = hop_length * limit;
    auto &jobs = batch.jobs;
    singles = jobs.size();
    auto first = jobs.begin() + begin;
    auto last = jobs.end();
    auto small = [&](Job job) { return batch.clips[job.index].n < pack_limit; };
    if (batch.longest >= min_samples && jobs.size() - begin > size_t(available)) {
        size_t count = 0, longest = 0, frames = 0;
        for (auto it = first; it != last; ++it) {
            if (small(*it)) {
                ++count;
                size_t n = batch.clips[it->index].n;
                longest = std::max(longest, n);
                frames += frame_count(n);
            }
        }
        if (count >= 2 * size_t(available) ||
            (count > size_t(available) && longest < pack_limit / 2)) {
            singles -= count;
            if (singles > begin)
                last = std::stable_partition(first, last, [&](Job job) { return !small(job); });
            else
                last = first;
            pack(batch, count, longest, frames, available, wide);
        }
    }
    auto heavier = [](Job a, Job b) { return a.samples > b.samples; };
    if (available > 1 && !std::is_sorted(first, last, heavier))
        std::sort(first, last, heavier);

    allocate(batch, begin, available);
}

void Plan::allocate(const Batch &batch, size_t begin, int available) {
    const auto &jobs = batch.jobs;
    double total = batch.total;
    while (available && begin + workers < singles) {
        const double cost = jobs[begin + workers].cost();
        const int reserve = begin + workers + 1 < jobs.size() && available > 1;
        int target = int(available * cost / std::max(cost, total) + .5);
        if (!workers && begin + 1 < singles && cost >= 2 * jobs[begin + 1].cost()) {
            size_t windows = (jobs[begin].samples + chunk_samples - 1) / chunk_samples;
            if (windows > 1 && windows <= size_t(target)) {
                int step = int(windows);
                int rounded = (target + step - 1) / step * step;
                if (rounded <= std::min(Team::maximum, available - reserve))
                    target = rounded;
            }
        }
        const int share = std::clamp(target, 1, std::min(Team::maximum, available - reserve));
        shares[workers++] = share;
        total -= cost;
        available -= share;
    }
    if (singles < jobs.size()) {
        size_t groups = ends.empty() ? (jobs.size() - singles - 1) / group + 1 : ends.size();
        const int packed = int(std::min<size_t>(available, groups));
        std::fill_n(shares + workers, packed, 1);
        workers += packed;
    }
}
}

#pragma once
#include "audio.h"
#include "parallel.h"
#include <utility>
#include <vector>

namespace astra::batch {
struct Job {
    size_t index, samples;
    double cost() const { return samples + 1024.; }
};

struct Batch {
    const astraf0_clip *clips;
    std::vector<Job> jobs;
    size_t longest = 0;
    double total = 0;

    Batch(const astraf0_clip *clips, size_t count);
    void restore() const;
    int cold(int jobs) const;
    int warm(int jobs) const;
    void prefer_short_first();

  private:
    std::vector<std::pair<size_t, size_t>> copies;
};

struct Schedule {
    size_t begin, end;
    int threads;
    int lead_share = 0, tail_share = 0;
};
Schedule schedule(Batch &batch, size_t begin, int slots, int pack_frames);

struct Plan {
    Plan(size_t end, int count, int share);
    Plan(Batch &batch, size_t begin, int available, int pack_frames);

    size_t singles;
    int workers = 0;
    size_t start(size_t pos) const;
    int threads(size_t pos) const { return pos < size_t(workers) ? shares[pos] : 1; }

  private:
    size_t group = 1;
    std::vector<size_t> ends;
    int shares[Team::batch_maximum];
    void pack(const Batch &batch, size_t count, size_t longest, size_t frames, size_t available,
              bool wide);
    void allocate(const Batch &batch, size_t begin, int available);
};
}

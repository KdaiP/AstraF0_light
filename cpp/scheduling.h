#pragma once
#include "parallel.h"
#include "timing.h"
#include <algorithm>

namespace astra {
int available_cpus();
int cpu_quota();

template <class Duration>
int split_wave(int jobs, int slots, const Duration &duration) {
    int cut = jobs;
    double best = duration(jobs) * .92;
    for (int first = jobs - 1; first * 2 >= jobs; --first) {
        const int share = std::min(Team::maximum, slots / first);
        const double time = 1. / share + duration(jobs - first);
        if (time < best) {
            best = time;
            cut = first;
        }
    }
    return cut;
}

struct ThreadPolicy {
    int cpus, quota, jobs;
    bool batch, manual;

    int available() const {
        if (manual)
            return cpus;
        int count = cpus;
        if (jobs == 1 && count > 14)
            count = std::max(14, count - 2);
        if (batch && count > Team::maximum && jobs < count)
            count = std::max(Team::maximum, count - 2);
        return count;
    }

    int capacity(int requested) const {
        if (manual) {
            if (!batch)
                return std::min(cpus, Team::maximum);
            return std::min(cpus, requested <= Team::batch_default ? Team::batch_default
                                                                   : Team::batch_maximum);
        }
        int count = available();
        if (count > Team::batch_default)
            count = std::max(Team::batch_default, count - count / 8);
        return std::min({count, quota, Team::batch_maximum});
    }

    bool leave_slot(int limit) const {
        return !manual && limit >= 4 && limit <= 16 && limit == available() && jobs * 3 <= limit;
    }
};

inline size_t batch_wait_us(int request, size_t samples, double total) {
    if (samples < 2 * sample_rate || request < 8 || samples * double(request) <= 2 * total ||
        total > request * chunk_samples)
        return 0;
    return std::min<size_t>(12000, samples / 64);
}
}

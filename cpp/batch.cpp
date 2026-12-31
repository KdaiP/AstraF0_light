#include "batch.h"
#include "batch_plan.h"
#include "inference.h"
#include <algorithm>
#include <atomic>
#include <new>

namespace astra::batch {
namespace {
struct BatchError {
    size_t index;
    int status;
};

BatchError process_group(Predict *predict, BatchWorker &worker, const Batch &batch, size_t first,
                         size_t end, float threshold) {
    size_t index = batch.jobs[first].index;
    try {
        if (worker.pending)
            worker.pending->count = 0;
        for (size_t j = first; j < end; ++j) {
            index = batch.jobs[j].index;
            const auto &clip = batch.clips[index];
            int status = predict(view(clip), threshold, clip.hz, clip.confidence, &worker);
            if (status)
                return {index, status};
        }
        if (worker.pending && worker.pending->count) {
            index = batch.jobs[first].index;
            worker.pending->run(*worker.pending, threshold, worker.work);
        }
        return {};
    } catch (const std::bad_alloc &) {
        return {index, -2};
    }
}

void run_wave(const Batch &batch, const Plan &plan, size_t begin, size_t stop, Predict *predict,
              float threshold, BatchError &failure) {
    std::atomic<size_t> next{begin}, first_error{failure.index};
    BatchError errors[Team::batch_maximum]{};
    Team::once(plan.workers, [&](int id) {
        BatchWorker worker;
        ShortBatch pending;
        size_t earliest = failure.index;
        for (;;) {
            const size_t pos = next.fetch_add(1, std::memory_order_relaxed);
            const bool packed = pos >= plan.singles;
            size_t first = plan.start(pos);
            if (first >= stop)
                break;
            if (batch.jobs[first].index >= first_error.load(std::memory_order_relaxed))
                continue;
            worker.threads = plan.threads(pos - begin);
            worker.pending = packed ? &pending : nullptr;
            size_t end = std::min(stop, plan.start(pos + 1));
            auto error = process_group(predict, worker, batch, first, end, threshold);
            if (error.status && error.index < earliest) {
                earliest = error.index;
                errors[id] = error;
                size_t old = first_error.load(std::memory_order_relaxed);
                while (earliest < old && !first_error.compare_exchange_weak(
                                             old, earliest, std::memory_order_relaxed)) {
                }
            }
        }
    });
    for (auto error : errors)
        if (error.status && error.index < failure.index)
            failure = error;
}

size_t drain_serial(Batch &batch, ThreadBudget &budget, Predict *predict, float threshold,
                    BatchError &failure) {
    BatchWorker worker;
    size_t begin = 0;
    while (!budget.retry(begin ? 0 : batch.jobs.front().samples, batch.total)) {
        if (!begin)
            batch.prefer_short_first();
        auto error = process_group(predict, worker, batch, begin, begin + 1, threshold);
        if (error.status)
            failure = error;
        batch.total -= batch.jobs[begin++].cost();
        if (begin == batch.jobs.size() || batch.jobs[begin].index >= failure.index)
            return batch.jobs.size();
    }
    return begin;
}

BatchError run(Batch &batch, const Backend &kernel, float threshold, size_t count) {
    BatchError failure{count, 0};
    const size_t end = batch.jobs.size();
    const int jobs = int(std::min<size_t>(end, Team::batch_maximum));
    ThreadBudget budget(batch.cold(jobs), batch.warm(jobs), jobs, true);
    const auto predict = kernel.predict;
    size_t begin = 0;
    if (budget.deferred()) {
        begin = drain_serial(batch, budget, predict, threshold, failure);
        if (begin == end)
            return failure;
    }
    const auto waves = schedule(batch, begin, budget.count, kernel.pack_frames);
    if (waves.lead_share) {
        Plan lead(waves.begin, int(waves.begin - begin), waves.lead_share);
        run_wave(batch, lead, begin, waves.begin, predict, threshold, failure);
    }
    Plan main(batch, waves.begin, waves.threads, kernel.pack_frames);
    run_wave(batch, main, waves.begin, waves.end, predict, threshold, failure);
    if (waves.tail_share) {
        Plan tail(end, int(end - waves.end), waves.tail_share);
        run_wave(batch, tail, waves.end, end, predict, threshold, failure);
    }
    return failure;
}
}

int execute(const Backend &kernel, const astraf0_clip *clips, size_t count, float threshold,
            size_t &failed) {
    Batch batch(clips, count);
    const auto failure = run(batch, kernel, threshold, count);
    failed = failure.index;
    if (!failure.status)
        batch.restore();
    return failure.status;
}
}

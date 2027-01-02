#include "inference.h"
#include "audio_windows.h"
#include <algorithm>
#include <atomic>
#include <new>

namespace astra {
namespace {

ThreadBudget window_budget(const Operations &ops, size_t windows, const BatchWorker *batch) {
    const int groups = int(std::min<size_t>(windows, Team::maximum));
    const int cold = groups == 1 ? ops.cold : groups * std::min(6, Team::maximum / groups);
    const int warm = groups == 1 ? ops.warm : (groups <= Team::maximum / 2 ? Team::maximum : cold);
    if (batch)
        return ThreadBudget(std::min(batch->threads, warm));
    return ThreadBudget(cold, warm, groups);
}

struct Recording {
    const Operations &ops;
    Audio input;
    float *hz, *confidence;
    BatchWorker *batch;
    Normalization level;

    int finish_without_signal() const {
        if (level.state == SignalState::Invalid)
            return -1;
        std::fill_n(hz, frame_count(input.size), 0.f);
        std::fill_n(confidence, frame_count(input.size), 0.f);
        return 0;
    }

    bool ready(Team &team) {
        if (level.state == SignalState::Pending)
            level = measure_peak(input, ops.scan, &team);
        return level.state == SignalState::Ready;
    }

    void launch(Team &team, const Window &window, int length) const {
        if (window.warm && length >= ops.parallel_min)
            team.launch(window.threads, ops.worker);
    }

    int single(const ThreadBudget &budget) {
        [[maybe_unused]] FlushSubnormals flush;
        Workspace local;
        const int n = int(input.size);
        Window window{n, budget.count, budget.warm, batch ? batch->work : local};
        Team team;
        launch(team, window, n);
        if (!ready(team))
            return finish_without_signal();
        ops.segment(window, team, input, 0, n, level.scale, hz, confidence);
        return 0;
    }

    void process(const Windows &jobs, const ThreadBudget &budget, size_t first, size_t stop,
                 int index, int workers) const {
        [[maybe_unused]] FlushSubnormals flush;
        const size_t start = first + index;
        const int limit = start + workers < stop ? int(chunk_samples + 2 * context_samples)
                                                 : jobs.span(start).length;
        const int threads = stop == jobs.count && stop - first == size_t(workers)
                                ? jobs.share(index, workers, budget.count)
                                : budget.count / workers;
        Workspace local;
        Window window{limit, threads, budget.warm, batch && !index ? batch->work : local};
        WindowSpan previous{};
        size_t source = 0;
        for (size_t i = start; i < stop; i += workers) {
            const auto span = jobs.span(i);
            const size_t first = jobs[i];
            size_t copy = first;
            if (span.length != previous.length || span.skip != previous.skip ||
                span.frames > previous.frames ||
                !input.same(span.left, previous.left, span.length)) {
                source = first * (chunk_samples / hop_length);
                window.trim = {int(span.skip),
                               frame_count(span.length) - int(span.skip + span.frames)};
                Team team;
                launch(team, window, span.length);
                ops.segment(window, team, input, span.left, span.length, level.scale, hz + source,
                            confidence + source);
                previous = span;
                ++copy;
            }
            for (; copy < jobs[i + 1]; ++copy) {
                const size_t offset = copy * (chunk_samples / hop_length);
                std::copy_n(hz + source, span.frames, hz + offset);
                std::copy_n(confidence + source, span.frames, confidence + offset);
            }
        }
    }

    int wave(const Windows &jobs, const ThreadBudget &budget, size_t first, size_t stop) {
        const int workers = int(std::min<size_t>(stop - first, budget.count));
        if (workers == 1 && level.state == SignalState::Ready) {
            process(jobs, budget, first, stop, 0, 1);
            return 0;
        }
        Team team;
        team.launch(workers, [](Team &team, int worker) {
            [[maybe_unused]] FlushSubnormals flush;
            team.worker(worker);
        });
        if (!ready(team))
            return finish_without_signal();

        std::atomic<bool> failed{false};
        team.ranges(team.size(), 1, [&](int index, int, int) {
            try {
                process(jobs, budget, first, stop, index, team.size());
            } catch (const std::bad_alloc &) {
                failed = true;
            }
        });
        return failed.load() ? -2 : 0;
    }

    int run() {
        Windows jobs(input.size);
        const auto budget = window_budget(ops, jobs.count, batch);
        if (jobs.count == 1)
            return single(budget);
        if (jobs.count >= 4 && budget.count > 1)
            jobs.group_repeats(input);
        const size_t cut = jobs.split(budget.count);
        int status = wave(jobs, budget, 0, cut);
        if (status || level.state != SignalState::Ready || cut == jobs.count)
            return status;
        return wave(jobs, budget, cut, jobs.count);
    }
};
}

int infer(const Operations &ops, Audio input, float threshold, float *hz, float *confidence,
          BatchWorker *batch) {
    auto level = inspect(input, ops.scan, ops.parallel_min);
    Recording recording{ops, input, hz, confidence, batch, level};
    if (level.state == SignalState::Silent || level.state == SignalState::Invalid)
        return recording.finish_without_signal();

    if (batch && batch->pending) {
        auto &pending = *batch->pending;
        pending.clips[pending.count++] = {input, level.scale, hz, confidence};
        pending.run = ops.packed;
        return 0;
    }

    int status = recording.run();
    if (!status && recording.level.state == SignalState::Ready)
        apply_threshold(hz, confidence, frame_count(input.size), threshold);
    return status;
}
}

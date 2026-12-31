#include "inference.h"
#include "model/packed.h"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-unroll-loops")
#endif

namespace astra::AF_TARGET {
namespace {

void entry(Team &team, int worker) {
    [[maybe_unused]] FlushSubnormals flush;
    [[maybe_unused]] TileScope scope;
    team.worker(worker);
}

const Network &network() {
    static const Network net;
    return net;
}

void packed(const ShortBatch &batch, float threshold, Workspace &work) {
    static_assert(PackedNetwork::samples <= echo_min_samples && PackedNetwork::samples <= 3072 &&
                  ShortBatch::max_frames <= 45);
    [[maybe_unused]] FlushSubnormals flush;
    Team team;
    PackedNetwork model{network(), batch.count};
    auto pcm = work.reserve(model.plan(batch));
    auto h = pcm + model.rows * D;
    for (int i = 0; i < batch.count; ++i) {
        const auto &clip = batch.clips[i];
        auto input = clip.input;
        int n = int(input.size);
        const float *x;
        if (input.format == Audio::F32 && input.step == 1 && clip.scale <= 1.f)
            x = static_cast<const float *>(input.data);
        else {
            dsp::convert(input, 0, n, clip.scale, team, pcm);
            x = pcm;
        }
        model.audio[i] = dsp::remove_bias(x, n, team, pcm);
        pcm += frame_count(n) * D;
    }
    model.run(batch, h, team);
    for (int i = 0; i < batch.count; ++i) {
        const auto &clip = batch.clips[i];
        const int n = int(clip.input.size);
        dsp::correct(model.audio[i], n, clip.hz, clip.confidence, team, h);
        apply_threshold(clip.hz, clip.confidence, frame_count(n), threshold);
    }
}

void segment(Window &window, Team &team, Audio input, size_t offset, int n, float scale,
             float *pitch, float *confidence) {
    const int limit = window.limit, threads = window.threads;
    auto &work = window.work;
    auto &pcm = window.pcm;
    Layout plan(limit, threads);
    const float *x;
    bool borrowed = false;
    if (input.step == 1 && input.format == Audio::F32 && scale <= 1.f) {
        x = static_cast<const float *>(input.data) + offset;
    } else {
        borrowed = !pcm;
        float *out =
            borrowed ? work.reserve(plan.capacity) + Layout::pcm_offset(threads) : window.audio();
        dsp::convert(input, offset, n, scale, team, out);
        x = out;
    }
    if (dsp::prepare(x, n, pitch, confidence, window, team))
        return;
    if (!window.warm || n < echo_min_samples)
        team.launch(threads, entry);
    const auto &net = network();
    if (team.size() != threads) {
        if (borrowed && !pcm) {
            std::copy_n(x, n, window.audio());
            x = pcm.get();
        }
        plan = Layout(limit, team.size());
    }
    float *h = work.reserve(plan.capacity);
    net.run(x, n, pitch, confidence, team, plan, h, [&](float *out) {
        if (borrowed && !pcm) {
            dsp::convert(input, offset, n, scale, team, out);
            x = out;
        }
        return x;
    });
    dsp::correct(x, n, pitch, confidence, team, h + frame_count(n) * D);
}

}

int predict(Audio input, float threshold, float *hz, float *c, BatchWorker *batch) {
    const size_t frames = frame_count(input.size);
    const Operations ops{parallelism(frames),
                         repeated_parallelism(frames, Rows),
                         echo_min_samples,
                         entry,
                         dsp::scan_samples,
                         segment,
                         packed};
    return infer(ops, input, threshold, hz, c, batch);
}
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

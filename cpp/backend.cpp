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
    [[maybe_unused]] FlushSubnormals flush;
    PackedNetwork model{network(), batch.count};
    auto h = work.reserve(model.plan(batch));
    model.run(batch, h);
    for (int i = 0; i < batch.count; ++i) {
        const auto &clip = batch.clips[i];
        apply_threshold(clip.hz, clip.confidence, frame_count(clip.input.size), threshold);
    }
}

void segment(Window &window, Team &team, Audio input, size_t offset, int n, float scale,
             float *pitch, float *confidence) {
    if (!window.warm || n < parallel_scan_samples)
        team.launch(window.threads, entry);
    const Layout plan(window.limit, team.size(), input.direct(scale));
    auto h = window.work.reserve(plan.capacity);
    auto pcm = h + Layout::pcm_offset(team.size());
    const float *x = dsp::samples(input, offset, n, scale, team, pcm);
    network().run(x, n, pitch, confidence, team, plan, h, window.trim);
}

}

int predict(Audio input, float threshold, float *hz, float *c, BatchWorker *batch) {
    const size_t frames = frame_count(input.size);
    const Operations ops{parallelism(frames),
                         repeated_parallelism(frames, Rows),
                         parallel_scan_samples,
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

#pragma once
#include "network.h"
#include "inference.h"

namespace astra::AF_TARGET {
struct PackedNetwork {
    static constexpr int max_clips = ShortBatch::max_clips;
    const Network &net;
    int count;
    int high[max_clips + 1]{}, low[max_clips + 1]{};
    int rows, reflected;

    AF_COMPACT int plan(const ShortBatch &batch) {
        for (int i = 0; i < count; ++i) {
            const int m = frame_count(int(batch.clips[i].input.size));
            high[i + 1] = high[i] + m;
            low[i + 1] = low[i] + (m + 3) / 4;
        }
        rows = high[count];
        reflected = rows * FFT::hop + count * (2 * FFT::L - FFT::hop);
        const int analysis = mel_storage(rows) + reflected + FFT::independent_floats;
        auto branch_size = [](int n) {
            return (n + Block::halo) * Block::stride + n * D +
                   gate_workspace(std::min(n, gate_rows));
        };
        const int branch = std::max(low[count] * D + branch_size(low[count]), branch_size(rows));
        static_assert(M <= 512);
        return std::max(analysis,
                        rows * D + std::max(std::min(rows, ProjectionRows) * 512, branch));
    }

    template <int Layers>
    AF_COMPACT void branch(const Block (&layers)[Layers], float *x, const int *start,
                           float *a) const {
        const int total = start[count];
        auto b = a + (total + Block::halo) * Block::stride;
        for (const auto &layer : layers) {
            Block::prepare(x, a, 0, total);
            for (int i = 0; i < count; ++i) {
                const int n = start[i + 1] - start[i];
                layer.conv.short_rows(a + start[i] * Block::stride, b + start[i] * D, n, 0, n);
            }
            layer.update(x, b, total);
        }
    }

    template <class F> AF_COMPACT void slices(int base, int n, const F &fn) const {
        for (int i = 0; i < count && high[i] < base + n; ++i) {
            const int first = std::max(base, high[i]);
            const int end = std::min(base + n, high[i + 1]);
            if (first < end)
                fn(i, first - high[i], first - base, end - first);
        }
    }

    AF_COMPACT void run(const ShortBatch &batch, float *h) const {
        auto stem = h + rows * D;
        auto frames = h + mel_storage(rows);
        dsp::short_spectra(batch, high, h, frames, frames + reflected);
        [[maybe_unused]] TileScope tiles;
        static_assert(ProjectionRows * D >= (ProjectionRows + 1) * mel_stride);
        for (int base = (rows - 1) / ProjectionRows * ProjectionRows; base >= 0;
             base -= ProjectionRows) {
            const int n = std::min(rows - base, ProjectionRows);
            slices(base, n, [&](int i, int t, int offset, int length) {
                net.stem(h + high[i] * mel_stride, t, length, high[i + 1] - high[i],
                         stem + offset * 512);
            });
            project(net.w.proj, stem, h + D * base, n);
            normalize(net.w.norm, h + D * base, n);
        }
        auto l = stem;
        for (int i = 0; i < count; ++i)
            Network::downsample(h + high[i] * D, l + low[i] * D, high[i + 1] - high[i], 0,
                                low[i + 1] - low[i]);
        branch(net.low, l, low, l + low[count] * D);
        for (int i = 0; i < count; ++i)
            net.upsample(h + high[i] * D, l + low[i] * D, high[i + 1] - high[i], 0,
                         low[i + 1] - low[i]);
        branch(net.high, h, high, stem);
        normalize(net.w.end, h, rows);
        for (int base = 0; base < rows; base += ProjectionRows) {
            const int n = std::min(rows - base, ProjectionRows);
            project(net.w.head, h + base * D, stem, n);
            slices(base, n, [&](int i, int t, int offset, int length) {
                const auto &clip = batch.clips[i];
                net.decode(stem + offset * M, clip.hz + t, clip.confidence + t, length);
            });
        }
    }
};
}

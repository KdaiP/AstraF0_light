#pragma once
#include "network.h"
#include "inference.h"

namespace astra::AF_TARGET {
struct PackedNetwork {
    static constexpr int samples = ShortBatch::max_frames * FFT::hop;
    static constexpr int max_clips = ShortBatch::max_clips;
    const Network &net;
    int count;
    int high[max_clips + 1]{}, low[max_clips + 1]{};
    const float *audio[max_clips];
    bool short_fft = true;
    int rows, reflected;

    int plan(const ShortBatch &batch) {
        for (int i = 0; i < count; ++i) {
            const int n = int(batch.clips[i].input.size);
            const int m = frame_count(n);
            high[i + 1] = high[i] + m;
            low[i + 1] = low[i] + (m + 3) / 4;
            short_fft &= n < 1600;
        }
        rows = high[count];
        reflected = rows * FFT::hop + count * (2 * FFT::L - FFT::hop);
        const int analysis = rows * mel_bins + (short_fft ? reflected + FFT::independent_floats
                                                          : samples + Layout::fft_pitch);
        const int branch = low[count] * D + (rows + Block::halo) * Block::stride + rows * D +
                           gate_workspace(std::min(rows, gate_rows));
        const int decode = rows * M + ShortBatch::max_frames * 9;
        return rows * D + std::max(analysis, rows * D + std::max({rows * 512, branch, decode}));
    }

    template <int Layers>
    void branch(const Block (&layers)[Layers], float *x, const int *start, float *a) const {
        auto b = a + (rows + Block::halo) * Block::stride;
        const int total = start[count];
        for (const auto &layer : layers) {
            Block::prepare(x, a, 0, total);
            for (int i = 0; i < count; ++i) {
                const int n = start[i + 1] - start[i];
                layer.conv.short_rows(a + start[i] * Block::stride, b + start[i] * D, n, 0, n);
            }
            layer.update(x, b, total);
        }
    }

    void run(const ShortBatch &batch, float *h, Team &team) {
        [[maybe_unused]] TileScope tiles;
        auto stem = h + rows * D;
        auto scratch = h + rows * mel_bins;
        if (short_fft)
            dsp::short_spectra(batch, audio, high, scratch, h, scratch + reflected, team);
        else
            for (int i = 0; i < count; ++i)
                dsp::spectra(audio[i], int(batch.clips[i].input.size), h + high[i] * mel_bins,
                             scratch, team, scratch + samples, Layout::fft_pitch);
        for (int i = 0; i < count; ++i) {
            const int m = high[i + 1] - high[i];
            auto mel = h + high[i] * mel_bins;
            for (int t = 0; t < m; t += ProjectionRows)
                net.stem(mel, t, std::min(m - t, ProjectionRows), m, false,
                         stem + (high[i] + t) * 512);
        }
        for (int i = 0; i < high[count]; i += ProjectionRows) {
            const int n = std::min(high[count] - i, ProjectionRows);
            project(net.w.proj, stem + 512 * i, h + D * i, n);
            normalize(net.w.norm, h + D * i, n);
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
        static_assert(M <= 512);
        normalize(net.w.end, h, high[count]);
        for (int i = 0; i < high[count]; i += ProjectionRows)
            project(net.w.head, h + i * D, stem + i * M, std::min(high[count] - i, ProjectionRows));
        for (int i = 0; i < count; ++i) {
            const auto &clip = batch.clips[i];
            net.decode<true>(int(clip.input.size), clip.hz, clip.confidence, team,
                             high[i + 1] - high[i], false, false, h + high[i] * D, stem + rows * M,
                             stem + high[i] * M, 0, [&](float *) { return audio[i]; });
        }
    }
};
}

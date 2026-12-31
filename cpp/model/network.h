#pragma once
#include "kernels/kernels.h"
#include "signal_ops.h"

namespace astra::AF_TARGET {
inline int repeat_period(const float *p, int n, int stride) {
    if (n <= 4 || std::memcmp(p, p + 4 * stride, sizeof(float)) ||
        std::memcmp(p, p + 4 * stride, (n - 4) * stride * sizeof(float)))
        return 0;
    return std::memcmp(p, p + stride, 3 * stride * sizeof(float)) ? 4 : 1;
}

inline bool repeats_to(const float *p, int count, int end, int stride) {
    return !std::memcmp(p + (count - 4) * stride, p + count * stride,
                        (end - count) * stride * sizeof(float));
}

inline void repeat_rows(float *p, int n, int active) {
    for (int filled = active; filled < n; filled *= 2)
        std::copy_n(p, std::min(filled, n - filled) * D, p + filled * D);
}

constexpr int projection_grain = row_grain(Rows);

template <class F> inline void projections(Team &team, int n, bool sparse, const F &fn) {
    constexpr int grain = std::min(32, Batch);
    static_assert(grain % Rows == 0);
    if (!sparse || n < 2 * team.size() * grain || team.size() == 1) {
        team.ranges(n, projection_grain, fn);
        return;
    }
    std::atomic<int> next{team.size() * grain};
    team.ranges(team.size(), 1, [&](int, int, int worker) {
        for (int i = worker * grain; i < n; i = next.fetch_add(grain, std::memory_order_relaxed))
            fn(i, std::min(n, i + grain), worker);
    });
}

struct Block {
    const Layer &layer;
    Convolution conv;
    explicit Block(const Layer &l) : layer(l), conv(l) {}

    static constexpr int stride = Convolution::stride;
    static constexpr int halo = 15;
    static constexpr int tile = Batch >= 2 * halo ? Batch : 2 * Batch;
    static_assert(tile >= 2 * halo);
    static_assert(ProjectionRows % Rows == 0);
    static constexpr int padding = 2 * halo + Convolution::block - 1;
    static int workspace(int rows) {
        int size = std::min(Batch, rows);
        constexpr int width = Convolution::block;
        int padded = (size + width - 1) / width * width;
        return std::max(padded * D, size * D + gate_workspace(std::min(size, gate_rows)));
    }

    static int storage(int rows, int threads, bool pipeline) {
        if (threads == 1 && rows <= halo)
            return (rows + halo) * stride;
        if (threads == 1)
            rows = std::min(rows, tile);
        return (pipeline ? 2 : 1) * (rows + padding) * stride;
    }

    [[gnu::noinline]] static void prepare(const float *x, float *a, int first, int end) {
        for (int start = first; start < end; start += Batch) {
            int rows = std::min(Batch, end - start);
            alignas(64) float inv[Batch];
            const float *src = x + start * D;
            auto dst = a + (halo + start) * stride;
            inverse_rms(src, rows, inv);
            for (int i = 0; i < rows; i++)
                Convolution::prepare(src + i * D, dst + i * stride, inv[i]);
        }
    }

    [[gnu::noinline]] void update(float *x, float *b, int active) const {
        float *tmp = b + active * D;
        for (int offset = 0; offset < active; offset += gate_rows) {
            int rows = std::min(gate_rows, active - offset);
            auto v = b + offset * D;
            gated(layer.first, v, rows, tmp);
            gated(layer.second, v, rows, tmp);
            project<true>(layer.last, v, x + offset * D, rows);
        }
    }

    [[gnu::noinline]] void apply(float *x, const float *a, float *b, int first, int end, int frames,
                                 int base = 0) const {
        static_assert(Batch % Convolution::block == 0);
        for (int start = first; start < end;) {
            int count = std::min(end - start, Batch);
            int active = count;
            if (int residual = repeat_period(x + start * D, count, D)) {
                int input = repeat_period(a + start * stride, count + 2 * halo, stride);
                if (input) {
                    active = std::max(residual, input);
                    if (count < end - start && repeats_to(x, start + count, end, D) &&
                        repeats_to(a, start + count + 2 * halo, end + 2 * halo, stride))
                        count = end - start;
                }
            }
            conv(a + start * stride, b, active, base + start, frames);
            update(x + start * D, b, active);
            if (active < count)
                repeat_rows(x + start * D, count, active);
            start += count;
        }
    }

    void serial(float *x, int n, float *a, float *scratch) const {
        if (n <= halo) {
            static_assert(halo <= Batch);
            prepare(x, a, 0, n);
            conv.short_rows(a, scratch, n, 0, n);
            update(x, scratch, n);
            return;
        }
        std::fill_n(a, halo * stride, 0.f);
        for (int base = 0; base < n; base += tile) {
            int size = std::min(tile, n - base);
            int kept = base ? std::min(halo, size) : 0;
            int stop = std::min(size + halo, n - base);
            prepare(x + base * D, a, kept, stop);
            std::fill(a + (halo + stop) * stride, a + (size + padding) * stride, 0.f);
            apply(x + base * D, a, scratch, 0, size, n, base);
            if (base + size < n)
                std::copy_n(a + size * stride, 2 * halo * stride, a);
        }
    }

    template <int Layers, class Input, class Output>
    static void branch(const Block (&layers)[Layers], float *x, int n, Team &team, float *scratch,
                       int pitch, bool sparse, bool pipeline, const Input &input,
                       const Output &output) {
        float *next = x + n * D;
        if (team.size() == 1) {
            input(0, n);
            for (auto &layer : layers)
                layer.serial(x, n, next, scratch);
            output(0, n);
            return;
        }
        auto pad = [&](float *p) {
            std::fill_n(p, halo * stride, 0.f);
            std::fill_n(p + (halo + n) * stride, (padding - halo) * stride, 0.f);
        };
        float *current = next;
        pad(current);
        if (pipeline) {
            next += (n + padding) * stride;
            pad(next);
        }
        team.ranges(n, projection_grain, [&](int first, int end, int) {
            input(first, end);
            prepare(x, current, first, end);
        });
        for (int i = 0; i < Layers; ++i) {
            projections(team, n, sparse, [&](int first, int end, int worker) {
                layers[i].apply(x, current, scratch + worker * pitch, first, end, n);
                if (i + 1 == Layers)
                    output(first, end);
                else if (pipeline)
                    prepare(x, next, first, end);
            });
            if (pipeline)
                std::swap(current, next);
            else if (i + 1 < Layers)
                team.ranges(n, projection_grain,
                            [&](int first, int end, int) { prepare(x, current, first, end); });
        }
    }
};

struct ConstantRun {
    static constexpr int low_layers = sizeof(Weights::low) / sizeof(Layer);
    static constexpr int high_layers = sizeof(Weights::high) / sizeof(Layer);
    static constexpr int radius = 1 + low_layers * Block::halo * 4 + 3 + high_layers * Block::halo;
    static constexpr int keep = 2 * radius + 4;
    static constexpr int min_run = keep + 64;
    int first = 0, removed = 0;

    void compact(float *mel, int &n, bool reverse) {
        int longest = 0;
        for (int i = 0; i + min_run <= n;) {
            int end = i + 1;
            while (end < n && !std::memcmp(mel + (end - 1) * mel_bins, mel + end * mel_bins,
                                           mel_bins * sizeof(float)))
                ++end;
            if (end - i > longest) {
                first = i;
                longest = end - i;
            }
            i = end;
        }
        if (longest < min_run)
            return;
        removed = (longest - keep) / 4 * 4;
        int stop = first + longest;
        std::memmove(mel + (stop - removed) * mel_bins, mel + stop * mel_bins,
                     (n - stop) * mel_bins * sizeof(float));
        if (reverse)
            first = n - stop;
        n -= removed;
        first += radius;
    }
    void restore(float *h, int &n) const {
        if (!removed)
            return;
        int end = first + 4;
        std::memmove(h + (end + removed) * D, h + end * D, (n - end) * D * sizeof(float));
        repeat_rows(h + first * D, 4 + removed, 4);
        n += removed;
    }
};

struct Layout {
    static constexpr int fft_pitch = (FFT::work_floats + 15) & ~15;
    int capacity, fft_offset, pitch, stem_pitch, head_pitch;
    bool low_pipeline, high_pipeline;

    static int pcm_offset(int threads) { return threads == 1 ? 2 * FFT::L : 0; }

    Layout(int limit, int threads) {
        const bool serial = threads == 1;
        const int frames = frame_count(limit), lowRows = (frames + 3) / 4;

        int fft_workers = std::min(threads, (frames + FFT::B - 1) / FFT::B);
        int spectra = frames * (serial ? D : D + mel_bins);
        fft_offset = spectra + pcm_offset(threads);
        int direction = frames > 45 ? Direction::buffers * Direction::buffer_size(frames) : 0;
        int analysis = fft_offset + std::max(fft_workers * fft_pitch, direction);
        int step = threads * projection_grain;
        int rows = (frames + step - 1) / step * projection_grain;
        int group = std::min(rows, ProjectionRows);
        pitch = Block::workspace(rows);
        low_pipeline = threads > 4;
        int low = lowRows * D + Block::storage(lowRows, threads, low_pipeline);
        int high = Block::storage(frames, threads, false);
        int base = frames * D + pitch * threads;
        int branches = base + std::max(low, high);
        stem_pitch = 512 * group;
        head_pitch = M * group;
        int decode = ((frames * (D + 5) + 15) & ~15) + head_pitch * threads;
        capacity = std::max({analysis, spectra + stem_pitch * threads, branches, decode});
        high_pipeline = threads > 8 && base + 2 * high <= capacity;
    }
};

struct Network {
    const Weights &w = weights(weight_layout);
    Stem stem{w};
    Block low[4] = {Block(w.low[0]), Block(w.low[1]), Block(w.low[2]), Block(w.low[3])};
    Block high[3] = {Block(w.high[0]), Block(w.high[1]), Block(w.high[2])};

    [[gnu::noinline]] static void downsample(const float *h, float *l, int m, int first, int end) {
        for (int i = first; i < end; i++) {
            auto t = h + i * 4 * D, u = h + std::min(m - 1, 4 * i + 1) * D,
                 v = h + std::min(m - 1, 4 * i + 2) * D, last = h + std::min(m - 1, 4 * i + 3) * D;
            for (int j = 0; j < D; j++)
                l[i * D + j] = .25f * (t[j] + u[j] + v[j] + last[j]);
        }
    }
    [[gnu::noinline]] void upsample(float *h, const float *l, int m, int first, int end) const {
        const int stop = std::min(4 * end, m);
        for (int i = 4 * first; i < stop; i++)
            for (int j = 0; j < D; j++)
                h[i * D + j] += w.ub[j] + w.up[i % 4][j] * l[(i / 4) * D + j];
    }

    template <class Reload>
    void run(const float *x, int n, float *f, float *c, Team &team, const Layout &plan, float *h,
             const Reload &reload) const {
        int m = frame_count(n);
        const int threads = team.size();
        const bool serial = threads == 1;
        const int capacity = plan.capacity, fft_offset = plan.fft_offset;
        const int pitch = plan.pitch, stem_pitch = plan.stem_pitch, head_pitch = plan.head_pitch;
        const bool low_pipeline = plan.low_pipeline, high_pipeline = plan.high_pipeline;
        auto end_buf = h + capacity;
        auto fft_tmp = h + fft_offset;
        auto mel = serial ? h : h + m * D;
        static_assert(D == FFT::hop);
        auto pcm = h + Layout::pcm_offset(threads);
        int silent = dsp::spectra(x, n, mel, pcm, team, fft_tmp, Layout::fft_pitch);
        const bool sparse = silent * 8 >= m;
        [[maybe_unused]] TileScope scope;
        static const Direction scan;
        bool reverse = m > 45 && scan(mel, m, fft_tmp, team) > Direction::threshold;
        ConstantRun pause;
        if (silent >= ConstantRun::min_run)
            pause.compact(mel, m, reverse);
        static_assert(ProjectionRows * D >= (ProjectionRows + 1) * mel_bins);
        if (reverse && serial)
            for (int i = 0; i < m / 2; ++i)
                std::swap_ranges(h + i * mel_bins, h + (i + 1) * mel_bins,
                                 h + (m - 1 - i) * mel_bins);
        projections(team, m, sparse, [&](int first, int end, int worker) {
            float *tmp = end_buf - (threads - worker) * stem_pitch;
            for (int offset = 0; offset < end - first; offset += ProjectionRows) {
                int i =
                    serial ? (m - 1 - offset) / ProjectionRows * ProjectionRows : first + offset;
                int rows = std::min(end - i, ProjectionRows);
                bool backwards = reverse && !serial;
                int start = backwards ? m - i - rows : i;
                int cycle = rows > 4 && i > 0 && i + rows < m
                                ? repeat_period(mel + (start - 1) * mel_bins, rows + 2, mel_bins)
                                : 0;
                int active = cycle ? cycle : rows;
                stem(mel, i, active, m, backwards, tmp);
                project(w.proj, tmp, h + i * D, active);
                normalize(w.norm, h + i * D, active);
                if (active < rows)
                    repeat_rows(h + i * D, rows, active);
            }
        });

        auto a = end_buf - threads * pitch;
        auto l = h + m * D;
        const int count = (m + 3) / 4;
        Block::branch(
            low, l, count, team, a, pitch, sparse, low_pipeline,
            [&](int first, int end) { downsample(h, l, m, first, end); },
            [&](int first, int end) { upsample(h, l, m, first, end); });

        auto identity = [](int, int) {};
        Block::branch(high, h, m, team, a, pitch, sparse, high_pipeline, identity, identity);
        pause.restore(h, m);
        decode(n, f, c, team, m, reverse, sparse, h, h + m * D, end_buf - threads * head_pitch,
               head_pitch, reload);
    }

    template <bool packed = false, class Reload>
    void decode(int n, float *f, float *c, Team &team, int m, bool reverse, bool sparse, float *h,
                float *l, float *a, int head_pitch, const Reload &reload) const {
        int candidates[Team::maximum] = {};
        auto hz = w.hz;
        projections(team, m, sparse, [&](int begin, int end, int worker) {
            float *logits = a + worker * head_pitch;
            int rivals = 0;
            for (int i = begin; i < end;) {
                int size = std::min(ProjectionRows, end - i);
                int cycle = packed ? 0 : repeat_period(h + i * D, size, D);
                if (cycle && i + size < end) {
                    int stop = std::min(i + 4 * ProjectionRows, end);
                    if (repeats_to(h, i + size, stop, D))
                        size = stop - i;
                }
                int active = cycle ? cycle : size;
                if constexpr (packed) {
                    logits = a + i * M;
                } else {
                    normalize(w.end, h + i * D, active);
                    project(w.head, h + i * D, logits, active);
                }
                if (active < size)
                    repeat_rows(h + i * D, size, active);
                rivals += dsp::decode_peaks(logits, hz, f, c, l, m, reverse, i, active, size);
                i += size;
            }
            candidates[worker] += rivals;
        });
        int rivals = 0;
        for (int n : candidates)
            rivals += n;
        auto state = dsp::classify(f, c, m, reverse, h, l, team);
        dsp::refine(reload(h), n, f, c, m, rivals, state, l);
    }
};

}

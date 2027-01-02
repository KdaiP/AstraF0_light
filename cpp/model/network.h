#pragma once
#include "kernels/kernels.h"
#include "signal_ops.h"

#if defined(__GNUC__) && !defined(__clang__) && defined(NDEBUG)
#define AF_COMPACT [[gnu::optimize("Os")]]
#else
#define AF_COMPACT
#endif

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

template <class F> AF_COMPACT inline void projections(Team &team, int n, bool sparse, const F &fn) {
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
    static_assert(Batch >= halo);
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
            rows = std::min(rows, Batch);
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

    AF_COMPACT void serial(float *x, int n, float *a, float *scratch, FrameTrim trim) const {
        if (n <= halo) {
            prepare(x, a, 0, n);
            conv.short_rows(a, scratch, n, 0, n);
            update(x, scratch, n);
            return;
        }
        const int end = n - trim.right;
        if (trim.left < halo)
            std::fill_n(a, (halo - trim.left) * stride, 0.f);
        for (int base = trim.left; base < end; base += Batch) {
            int size = std::min(Batch, end - base);
            int kept = base == trim.left ? -std::min(halo, base) : std::min(halo, size);
            int stop = std::min(size + halo, n - base);
            prepare(x + base * D, a, kept, stop);
            std::fill(a + (halo + stop) * stride, a + (size + padding) * stride, 0.f);
            apply(x + base * D, a, scratch, 0, size, n, base);
            if (base + size < end)
                std::memmove(a, a + size * stride, 2 * halo * stride * sizeof(float));
        }
    }

    template <int Layers, class Input, class Output>
    AF_COMPACT static void branch(const Block (&layers)[Layers], float *x, int n, Team &team,
                                  float *scratch, int pitch, bool sparse, bool pipeline,
                                  const Input &input, const Output &output, FrameTrim trim = {}) {
        auto needed = [&](int i) { return trim.expand((Layers - i - 1) * halo); };
        float *next = x + n * D;
        if (team.size() == 1) {
            input(0, n);
            for (int i = 0; i < Layers; ++i)
                layers[i].serial(x, n, next, scratch, needed(i));
            output(trim.left, n - trim.right, 0);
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
            const auto range = needed(i);
            if (pipeline && range.right && i + 1 < Layers)
                std::fill_n(next + (halo + n - range.right) * stride,
                            (Convolution::block - 1) * stride, 0.f);
            projections(team, range.size(n), sparse, [&](int first, int end, int worker) {
                first += range.left;
                end += range.left;
                layers[i].apply(x, current, scratch + worker * pitch, first, end, n);
                if (i + 1 == Layers)
                    output(first, end, worker);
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

struct ConstantRuns {
    static constexpr int low_layers = sizeof(Weights::low) / sizeof(Layer);
    static constexpr int high_layers = sizeof(Weights::high) / sizeof(Layer);
    static constexpr int radius = 1 + low_layers * Block::halo * 4 + 3 + high_layers * Block::halo;
    static constexpr int keep = 2 * radius + 4;
    static constexpr int min_run = keep + 64;
    struct Gap {
        int first, removed;
    };
    static constexpr int max_frames = frame_count(chunk_samples + 2 * context_samples);
    Gap gaps[max_frames / min_run];
    int count = 0;

    [[gnu::cold]] void compact(float *mel, int &n) {
        int copied = 0, removed = 0;
        for (int i = 0; i + min_run <= n;) {
            int end = i + 1;
            while (end < n && !std::memcmp(mel + i * mel_stride, mel + end * mel_stride,
                                           mel_stride * sizeof(float)))
                ++end;
            if (end - i >= min_run) {
                int drop = (end - i - keep) / 4 * 4;
                int stop = end - drop;
                if (removed)
                    std::memmove(mel + (copied - removed) * mel_stride, mel + copied * mel_stride,
                                 (stop - copied) * mel_stride * sizeof(float));
                gaps[count++] = {i + radius - removed, drop};
                copied = end;
                removed += drop;
            }
            i = end;
        }
        if (removed) {
            std::memmove(mel + (copied - removed) * mel_stride, mel + copied * mel_stride,
                         (n - copied) * mel_stride * sizeof(float));
            n -= removed;
        }
    }

    AF_COMPACT void restore(float *output, int n, int skip) const {
        for (int i = count - 1; i >= 0; --i) {
            auto [first, removed] = gaps[i];
            first -= skip;
            int end = first + 4;
            std::memmove(output + end + removed, output + end, (n - end) * sizeof(float));
            for (int j = 0; j < removed; j += 4)
                std::copy_n(output + first, 4, output + end + j);
            n += removed;
        }
    }
};

struct Layout {
    static constexpr int fft_pitch = (FFT::work_floats + 15) & ~15;
    int capacity, fft_offset, low_pitch, high_pitch, stem_pitch;
    bool low_pipeline, high_pipeline;

    static int pcm_offset(int threads) { return threads == 1 ? 2 * FFT::L : 0; }

    AF_COMPACT Layout(int limit, int threads, bool direct) {
        const bool serial = threads == 1;
        const int frames = frame_count(limit), lowRows = (frames + 3) / 4;

        int fft_workers = std::min(threads, (frames + FFT::B - 1) / FFT::B);
        int spectra = frames * D + (serial ? 0 : mel_storage(frames));
        fft_offset = direct ? (serial ? mel_storage(frames) : 0) : frames * D + pcm_offset(threads);
        int analysis = fft_offset + fft_workers * fft_pitch + (serial ? 0 : mel_storage(frames));
        auto slice = [threads](int n) {
            const int step = threads * projection_grain;
            return (n + step - 1) / step * projection_grain;
        };
        const int rows = slice(frames);
        const int group = std::min(rows, ProjectionRows);
        stem_pitch = 512 * group;
        low_pitch = Block::workspace(slice(lowRows));
        high_pitch = Block::workspace(rows);
        if (!serial)
            high_pitch = std::max(high_pitch, M * group);
        const int low = (frames + lowRows) * D + threads * low_pitch;
        const int high = frames * D + threads * high_pitch;
        capacity = std::max({analysis, spectra + stem_pitch * threads,
                             low + Block::storage(lowRows, threads, threads > 4),
                             high + Block::storage(frames, threads, false)});
        low_pipeline = !serial && low + Block::storage(lowRows, threads, true) <= capacity;
        high_pipeline = !serial && high + Block::storage(frames, threads, true) <= capacity;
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

    AF_COMPACT void run(const float *x, int n, float *f, float *c, Team &team, const Layout &plan,
                        float *h, FrameTrim trim) const {
        int m = frame_count(n);
        const int threads = team.size();
        const bool serial = threads == 1;
        const int capacity = plan.capacity, fft_offset = plan.fft_offset;
        const int stem_pitch = plan.stem_pitch, high_pitch = plan.high_pitch;
        const bool low_pipeline = plan.low_pipeline, high_pipeline = plan.high_pipeline;
        auto end_buf = h + capacity;
        auto fft_tmp = h + fft_offset;
        auto mel = serial ? h : end_buf - mel_storage(m);
        static_assert(D == FFT::hop);
        int silent = dsp::spectra(x, n, mel, team, fft_tmp, Layout::fft_pitch);
        const bool sparse = silent * 8 >= m;
        [[maybe_unused]] TileScope scope;
        ConstantRuns pause;
        if (silent >= ConstantRuns::min_run)
            pause.compact(mel, m);
        static_assert(ProjectionRows * D >= (ProjectionRows + 1) * mel_stride);
        projections(team, m, sparse, [&](int first, int end, int worker) {
            float *tmp = (serial ? end_buf : mel) - (threads - worker) * stem_pitch;
            for (int offset = 0; offset < end - first; offset += ProjectionRows) {
                int i =
                    serial ? (m - 1 - offset) / ProjectionRows * ProjectionRows : first + offset;
                int rows = std::min(end - i, ProjectionRows);
                int cycle = rows > 4 && i > 0 && i + rows < m
                                ? repeat_period(mel + (i - 1) * mel_stride, rows + 2, mel_stride)
                                : 0;
                int active = cycle ? cycle : rows;
                stem(mel, i, active, m, tmp);
                project(w.proj, tmp, h + i * D, active);
                normalize(w.norm, h + i * D, active);
                if (active < rows)
                    repeat_rows(h + i * D, rows, active);
            }
        });

        auto a = end_buf - threads * plan.low_pitch;
        auto l = h + m * D;
        const int count = (m + 3) / 4;
        Block::branch(
            low, l, count, team, a, plan.low_pitch, sparse, low_pipeline,
            [&](int first, int end) { downsample(h, l, m, first, end); },
            [&](int first, int end, int) { upsample(h, l, m, first, end); });

        const int step = serial ? stem_pitch : high_pitch;
        auto output = [&](int begin, int end, int worker) {
            float *logits = end_buf - (threads - worker) * step;
            for (int i = begin; i < end;) {
                int size = std::min(ProjectionRows, end - i);
                int cycle = repeat_period(h + i * D, size, D);
                if (cycle && i + size < end) {
                    int stop = std::min(i + 4 * ProjectionRows, end);
                    if (repeats_to(h, i + size, stop, D))
                        size = stop - i;
                }
                int active = cycle ? cycle : size;
                normalize(w.end, h + i * D, active);
                project(w.head, h + i * D, logits, active);
                int out = i - trim.left;
                decode(logits, f + out, c + out, active);
                for (int j = active; j < size; ++j) {
                    f[out + j] = f[out + j - active];
                    c[out + j] = c[out + j - active];
                }
                i += size;
            }
        };
        Block::branch(
            high, h, m, team, end_buf - threads * high_pitch, high_pitch, sparse, high_pipeline,
            [](int, int) {}, output, trim);
        static_assert(ConstantRuns::radius > frame_count(context_samples));
        const int outputs = trim.size(m);
        pause.restore(f, outputs, trim.left);
        pause.restore(c, outputs, trim.left);
    }

    [[gnu::noinline]] void decode(const float *logits, float *f, float *c, int count) const {
        static const float step = std::log2(LastHz / FirstHz) / (N - 1);
        for (int i = 0; i < count; ++i) {
            const auto peak = find_peak(logits + i * M);
            f[i] = std::clamp(w.hz[peak.k] * std::exp2(step * peak.off / peak.sum), MinHz, MaxHz);
            c[i] = peak.prob;
        }
    }
};

}

#pragma once
#include "timing.h"
#include "kernels/spectrum.h"

namespace astra::AF_TARGET {

constexpr int max_blocks = (chunk_samples + 2 * context_samples) / 1600;

[[gnu::cold, gnu::noinline]] static float lift_gain(const float *x, int n, bool low) {
    float sum = 0, power = 0;
    for (int first = 0; first < n; first += 1600) {
        int end = std::min(first + 1600, n);
        if (silent_span(x + first, end - first))
            continue;
        for (int j = first; j < end; ++j) {
            float v = std::min(.06f, std::abs(x[j]));
            sum += v;
            power += v * v;
        }
    }
    float level = std::min(std::sqrt(power / n + 1.e-12f), 2.f * sum / n);
    if (level < (low ? .012f : .002f))
        return std::min(8192.f, (low ? .014f : .045f) / std::max(1.e-7f, level));
    return 1.f;
}

[[gnu::noinline]] static const float *lift(const float *x, int n, float *tmp, bool low,
                                           Team &team) {
    if (low) {
        float g = lift_gain(x, n, true);
        team.ranges(n, 4096, [&](int first, int end, int) {
            apply_gain(x + first, tmp + first, end - first, g, g > 4);
        });
    } else {
        team.ranges(n, 1600, [&](int first, int end, int) {
            for (int i = first; i < end; i += 1600) {
                int stop = std::min(end, i + 1600);
                float g = lift_gain(x + i, stop - i, false);
                apply_gain(x + i, tmp + i, stop - i, g, g > 4);
            }
        });
    }
    return tmp;
}
[[gnu::cold, gnu::noinline]] static int gain_step(const float *x, int n, int boundary, int dir,
                                                  float level) {
    if (boundary <= 0 || boundary >= n)
        return 0;
    constexpr int span = 640;
    int lo = std::max(0, boundary - 1600), hi = std::min(n, boundary + 1600);
    float last = 0.f;
    bool found = false;
    for (int i = lo; i + 32 <= hi; i += 32) {
        float peak = peak32(x + i);
        if (last > 0.f && ((dir > 0 && peak > 8.f * last) || (dir < 0 && last > 8.f * peak))) {
            found = true;
            break;
        }
        last = peak;
    }
    if (!found)
        return 0;
    float envelope = 0;
    for (int t = -1600; t < 1600; ++t) {
        int i = boundary + dir * t;
        if (i < 0 || i >= n)
            continue;
        float sample = std::abs(x[i]);
        float prev = envelope;
        envelope = std::max(prev * .982f, sample);
        int p = dir > 0 ? i : i + 1;
        if (t <= -1520 || p < span || p + span > n || prev <= 1.e-7f || sample < 5.e-5f ||
            sample <= prev * 14.f)
            continue;
        const float *quiet = x + p - (dir > 0 ? span : 0);
        const float *loud = x + p - (dir < 0 ? span : 0);
        float a = 0, b = 0;
#pragma omp simd reduction(+ : a, b)
        for (int j = 0; j < span; ++j) {
            a += quiet[j] * quiet[j];
            b += loud[j] * loud[j];
        }
        if (b > span * 7.e-7f && a > span * level * level * 0.0625f && b > a * 256.f)
            return p;
    }
    return 0;
}

[[gnu::cold, gnu::noinline]] static bool restore_steps(const float *x, int n, float *tmp,
                                                       const float *levels, float rms, Team &team) {
    int blocks = n / 1600, active = 0;
    for (int i = 0; i < blocks; ++i)
        active += levels[i] > .003f;
    if (active < 2)
        return false;
    struct Step {
        int first, last;
        float gain;
    } steps[max_blocks / 2];
    int count = 0;
    float bound = std::min(.012f, rms * .12f);
    int next = 0;
    for (int b = 0; b < blocks;) {
        int start = b++;
        if (levels[start] >= bound)
            continue;
        float power = levels[start] * levels[start];
        while (b < blocks && levels[b] < bound) {
            power += levels[b] * levels[b];
            ++b;
        }
        if (b - start < 2 || power < 1.e-14f)
            continue;
        float level = std::sqrt(power / (b - start) + 1.e-12f);
        int left = gain_step(x, n, start * 1600, -1, level);
        int right = gain_step(x, n, b * 1600, 1, level);
        if (!left && !right)
            continue;
        int first = std::max(next, left ? left : start * 1600);
        int last = right ? right : (b == blocks ? n : b * 1600);
        if (first >= last)
            continue;
        float g = std::min(8192.f, std::clamp(1.3f * rms, .014f, .08f) / level);
        steps[count++] = {first, last, g};
        next = last;
    }
    if (!count)
        return false;
    const float base = rms < .012f ? lift_gain(x, n, true) : 1.f;
    team.ranges(n, 4096, [&](int first, int end, int) {
        auto gap = [&](int stop) {
            if (base != 1.f)
                apply_gain(x + first, tmp + first, stop - first, base, base > 4.f);
            else if (tmp != x)
                std::copy(x + first, x + stop, tmp + first);
            first = stop;
        };
        for (int i = 0; i < count && steps[i].first < end; ++i) {
            const auto &step = steps[i];
            if (step.last <= first)
                continue;
            if (step.first > first)
                gap(step.first);
            int stop = std::min(end, step.last);
            apply_gain(x + first, tmp + first, stop - first, step.gain, true);
            first = stop;
        }
        gap(end);
    });
    return true;
}

[[gnu::noinline]] inline void whiten_rows(float *__restrict out, int n,
                                          const float *__restrict mean, float gain, float avg) {
    for (int t = 0; t < n; t++)
#pragma omp simd
        for (int k = 0; k < 128; k++) {
            float &v = out[t * 128 + k];
            v = std::max(-11.512925f, v + mean[k] + gain * (v - avg));
        }
}

inline int features(const FFT &fft, const float *x, int n, float *out, float *pcm, Team &team,
                    float *scratch, int stride) {
    float total = 0, squares = 0;
    int quiet = 0, run = 0;
    int blocks = n / 1600;
    for (int t = 0; t < blocks; ++t) {
        float energy = 0;
#pragma omp simd reduction(+ : energy)
        for (int i = 0; i < 1600; i += 11)
            energy += x[1600 * t + i] * x[1600 * t + i];
        energy *= 1.f / 146;
        out[t] = std::sqrt(energy);
        total += out[t];
        run = energy < 6e-6f && energy > 1.e-13f ? run + 1 : 0;
        quiet = std::max(quiet, run);
        squares += energy;
    }
    float rms = std::sqrt(squares / std::max(1, blocks) + 1e-12f);
    float flat = total / (std::max(1, blocks) * rms);
    float context = std::clamp((blocks - 12) * .025f, 0.f, 1.f);
    float adjust = std::clamp((flat - 0.67f) * 8.f, 0.f, 1.f) * context;
    float gain = 1.f + adjust * (std::clamp(0.021f / rms, .14f, 1.f) - 1.f);
    float boost[max_blocks + 3] = {};
    bool expand = false;
    constexpr int radius = 3;
    for (int t = radius; t < blocks - radius; ++t) {
        if (out[t] >= 0.29f * rms || out[t] <= .025f * rms)
            continue;
        float lo = out[t], hi = out[t];
        for (int j = 1; j <= radius; ++j) {
            lo = std::min(lo, std::min(out[t - j], out[t + j]));
            hi = std::max(hi, std::max(out[t - j], out[t + j]));
        }
        if (hi < 0.29f * rms && lo > .025f * rms && lo > 0.55f * hi) {
            boost[t + 1] = std::min(.29f * rms / (hi + 1.e-6f), 3.1f);
            expand = true;
        }
    }
    bool low = rms < .012f || flat * rms < .006f;
    if (rms > .001f && flat < .90f && restore_steps(x, n, pcm, out, rms, team))
        x = pcm;
    else if (low || (rms > .035f && quiet >= 5 && quiet >= .32f * blocks))
        x = lift(x, n, pcm, low, team);

    int frames = frame_count(n);
    int zeros[Team::maximum] = {};
    team.ranges(frames, FFT::B, [&](int begin, int end, int worker) {
        int slot = std::min(worker, begin / FFT::B);
        zeros[worker] = fft.analyze(x, n, out, gain, begin, end, scratch + slot * stride);
    });
    int silent = 0;
    for (int count : zeros)
        silent += count;
    if (expand) {
        for (int j = 0; j < frames; ++j) {
            int t = j / 10 + 1;
            float a = .1f * (j % 10);
            float lift = std::max(boost[t], std::max(boost[t - 1] * (1.f - a), boost[t + 1] * a));
            if (lift > 0.f)
                for (int k = 0; k < mel_bins; ++k)
                    out[j * mel_bins + k] += lift;
        }
    }
    float whiten = context * std::clamp((flat - 0.89f) * 12.f, 0.f, 1.f);
    if (whiten > 0.f) {
        alignas(64) float mean[128] = {};
        for (int t = 0; t < frames; t += 5)
            for (int k = 0; k < 128; k++)
                mean[k] += out[t * 128 + k];
        float avg = 0;
        for (float &v : mean) {
            v /= ((frames + 4) / 5);
            avg += v * .0078125f;
        }
        int active = 0;
        for (float v : mean)
            active += v > -7.f;
        if (active <= 16)
            return silent;
        whiten *= std::min(1.f, (active - 16) * .0625f);
        for (int k = 0; k < 128; k++)
            mean[k] = whiten * (0.4f * (avg - mean[k]) - 1.2f * (k / 128.f - .5f));
        team.ranges(frames, FFT::B, [&](int first, int end, int) {
            whiten_rows(out + first * 128, end - first, mean, .095f * whiten, avg);
        });
    }
    return silent;
}

}

#pragma once
#include "kernels/common.h"
#include "auxiliary.h"

namespace astra::AF_TARGET {
struct Background {
    static float classify(float scene, int n, float salient, float total) {
        return -2.558844172f + 0.1858268056f * (scene / n + salient / std::max(.01f, total));
    }
    static float evidence(const float *h, const float *c, int n, bool reverse, Team &team) {
        static_assert(D == 160);
        if (n < 150)
            return -100.f;
        const auto &weights = BackgroundWeights::weights;
        alignas(64) float sums[3 * D];
        float total = 0, strongest = 0, energy = 0;
        team.ranges(D + 16, 16, [&](int first, int end, int) {
            if (end > D) {
                for (int i = 0; i < n; ++i) {
                    float w = c[reverse ? n - 1 - i : i];
                    total += w;
                    strongest = std::max(strongest, w);
                    energy += w * w * w;
                }
                end = D;
            }
            for (int j = first; j < end; j += 16) {
                alignas(64) float sum[16] = {}, square[16] = {}, weighted[16] = {};
                for (int i = 0; i < n; ++i) {
                    float w = c[reverse ? n - 1 - i : i];
#pragma omp simd
                    for (int k = 0; k < 16; k++) {
                        float x = h[i * D + j + k];
                        sum[k] += x;
                        square[k] += x * x;
                        weighted[k] += w * x;
                    }
                }
                std::copy_n(sum, 16, sums + j);
                std::copy_n(square, 16, sums + D + j);
                std::copy_n(weighted, 16, sums + 2 * D + j);
            }
        });
        float scene = 0, salient = 0;
        for (int j = 0; j < D; j++) {
            scene += sums[j] * weights[j] + sums[D + j] * weights[D + j];
            salient += sums[2 * D + j] * weights[2 * D + j];
        }
        float timbre = classify(scene, n, salient, total);
        float span = std::clamp((n - 150) / 800.f, 0.f, 1.f);
        float clarity = energy / (total + .01f);
        float diffuse = 41.f + 8.f * span - 50.f * strongest - 20.f * clarity;
        span *= span * span * span;
        float support = 20.f * span * std::max(0.f, strongest - .92f);
        float adjustment = std::clamp(diffuse - timbre, 0.f, 3.f);
        return timbre + span * adjustment - support;
    }
    [[gnu::cold, gnu::noinline]] static bool isolated(const float *x, int n, const float *f,
                                                      const float *c, int frames, bool strong) {
        constexpr int width = 640;
        int run = 0;
        for (int t = 0; t < frames; t += 2) {
            if (c[t] < .30f) {
                run = 0;
                continue;
            }
            int lag = int(float(sample_rate) / f[t] + .5f);
            auto *p = x + std::clamp(t * hop_length - (width + lag) / 2, 0, n - width - lag);
            float a = 0, b = 0, r = 0;
#pragma omp simd reduction(+ : a, b, r)
            for (int i = 0; i < width; i++) {
                a += p[i] * p[i];
                b += p[lag + i] * p[lag + i];
                r += p[i] * p[lag + i];
            }
            if (r > 0 && r * r > (strong ? .91f : .775f) * a * b + 1.e-22f) {
                if (!strong || ++run >= 3)
                    return true;
            } else
                run = 0;
        }
        return false;
    }
    [[gnu::noinline]] static void adjust(const float *x, int samples, float score, const float *f,
                                         float *c, int n, float *tmp) {
        if (score <= -5.0f)
            return;
        float peak = 0;
        for (int i = 0; i < n; i++)
            peak = std::max(peak, c[i]);
        float prior = std::clamp(score + 1.2f, -2.5f, 5.f);
        float reject = std::clamp(.5f + .58f * (prior - 59.f * (peak - .935f)), 0.f, 1.f);
        float evidence = std::max(0.f, score - 1.f);
        if (reject > 0.f && !isolated(x, samples, f, c, n, evidence * n > 1800.f)) {
            float gain = 1.f - .72f * reject * std::clamp((n - 150) * .01f, 0.f, 1.f);
            for (int i = 0; i < n; i++)
                c[i] *= gain;
        } else if (peak > .78f && peak < .976f && score < -.5f) {
            std::copy_n(c, n, tmp);
            for (int i = 0; i < n; i++) {
                if (tmp[i] < .15f || tmp[i] > .55f)
                    continue;
                float support = 0;
                for (int j = std::max(0, i - 5); j <= std::min(n - 1, i + 5); j++) {
                    int k = std::max(i, j);
                    if (i != j && std::abs(f[i] - f[j]) < .038f * f[k])
                        support += tmp[j];
                }
                c[i] *= 1.f + .25f * std::clamp((support - 1.4f) / 1.8f, 0.f, 1.f);
            }
        }
    }
};

[[gnu::noinline]] static void recover_masked(const float *x, int n, const float *f, float *c, int m,
                                             const float *width, float *tmp) {
    float mass = 0, power = 0, weighted = 0;
    for (int i = 0; i < m; ++i) {
        float e = 0;
        for (int j = i * hop_length; j < std::min(n, i * hop_length + hop_length); j += 7)
            e += x[j] * x[j];
        float w = c[i] * c[i];
        mass += w;
        power += e;
        weighted += e * w;
    }
    if (mass < 0.12f * m || weighted * m > 0.64f * mass * power)
        return;
    std::copy_n(c, m, tmp);
    for (int i = 3; i + 3 < m; ++i) {
        if (tmp[i] < .075f || tmp[i] > .42f || width[i] > 4.f)
            continue;
        float support = 0;
        for (int j = i - 3; j <= i + 3; ++j)
            if (std::abs(f[j] - f[i]) < .055f * f[i])
                support += std::min(.28f, tmp[j]);
        float gain = std::clamp(1.8f * (support - 0.7f), 0.f, 1.f);
        c[i] += gain * (.42f - c[i]);
    }
}

[[gnu::cold, gnu::noinline]] static void track_tuning(const float *f, float *c, int n, float scene,
                                                      bool melodic, const float *raw, float *tmp) {
    auto unit = [](float x) { return std::clamp(x, 0.f, 1.f); };
    float power = 0, sum = .01f;
    int steady = 0;
    for (int i = 0; i < n; ++i) {
        power += raw[i] * raw[i] * raw[i];
        sum += raw[i];
        if (i >= 2 && i + 2 < n && c[i] > .05f && c[i] < .60f &&
            std::abs(f[i + 2] - f[i]) < .004f * f[i] && std::abs(f[i - 2] - f[i]) < .004f * f[i])
            ++steady;
    }
    float clarity = power / sum;
    if (clarity > .72f || steady < .03f * n)
        return;
    auto phase = [](float x) {
        x = x - int(x);
        return 16.f * (x - .5f) * (std::abs(x - .5f) - .5f);
    };
    float *u = tmp + n, *v = u + n, *note = v + n;
    float x = 0, y = 0, total = .01f, center = 0;
    for (int i = 0; i < n; ++i) {
        float z = 17.31234f * ln(f[i]);
        note[i] = z;
        u[i] = phase(z);
        v[i] = phase(z + .25f);
        total += c[i];
        center += z * c[i];
        x += u[i] * c[i];
        y += v[i] * c[i];
        tmp[i] = c[i];
    }
    x /= total;
    y /= total;
    center /= total;
    float strength = std::sqrt(x * x + y * y);
    float background =
        unit((strength - 0.3f) * 4.f) * unit((scene + 4.5f) * .45f) * unit((0.45f - clarity) * 5.f);
    if (!melodic && background <= 0.f)
        return;
    float lead = melodic ? unit((.75f - clarity) * 8.f) : 0.f;
    for (int i = 8; i + 8 < n; ++i) {
        if (tmp[i] < .09f || (tmp[i] > .75f && background <= 0.f))
            continue;
        float still = 0, bend = 0, support = 0;
        for (int t : {-8, -4, -2, 2, 4, 8}) {
            float d = std::abs(f[i + t] - f[i]) / f[i];
            still += unit(1.f - d * 108.f);
            bend += unit(79.f * d) * unit(1.f - 16.f * d);
            support += tmp[i + t] * unit(1.f - 14.f * d);
        }
        float distance = std::abs(center - note[i]);
        float match = x * u[i] + y * v[i];
        float fixed = unit(.67f * still - .96f) * unit(12.f * (match + .02f));
        float voice = unit(.83f * bend - .50f) * unit(1.4f * (support - .45f)) *
                      unit(12.f * (.12f - match)) * unit(1.6f - .2f * distance);
        fixed = std::max(fixed, 0.6f * unit((distance - 6.f) * .25f));
        c[i] *=
            (1.f - .70f * (melodic ? 1.f : background) * fixed * unit(0.25f + 0.15f * distance)) *
            (1.f - .8f * background);
        c[i] += std::max(0.f, .50f - c[i]) * unit(1.7f * lead * voice);
    }
}

}

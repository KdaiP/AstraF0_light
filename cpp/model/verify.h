#pragma once
#include "timing.h"
#include "weights.h"
#include <vector>
#include <cmath>
#include <algorithm>

namespace astra::AF_TARGET {
struct Correlation {
    float xx, yy, xy;
};

[[gnu::noinline]] static Correlation window_terms(const float *a, const float *b, int width) {
    float xx = 0, yy = 0, xy = 0;
#pragma omp simd reduction(+ : xx, yy, xy)
    for (int j = 0; j < width; ++j) {
        xx += a[j] * a[j];
        yy += b[j] * b[j];
        xy += a[j] * b[j];
    }
    return {xx, yy, xy};
}

[[gnu::cold, gnu::noinline]] inline void verify_low(const float *x, int n, float *f, float *conf,
                                                    bool uncertain) {
    constexpr int width = 80, lag_limit = 64, pad = width / 2 + lag_limit / 2 + 2;
    int frames = frame_count(n);
    std::vector<float> filtered(n / 8 + 2 * pad);
    float *s = filtered.data() + pad;
    float dc = 0;
    float v[4] = {};
    for (int i = 0; i < n / 8; i++) {
        float a = 0;
        for (int k = 0; k < 8; k++)
            a += x[i * 8 + k];
        dc += .07f * (a - dc);
        a -= dc;
        s[i] = v[0] + 4 * (v[1] + v[3]) + 6 * v[2] + a;
        v[0] = v[1];
        v[1] = v[2];
        v[2] = v[3];
        v[3] = a;
    }
    struct Candidate {
        float hz, peak;
    };
    std::vector<Candidate> cand(frames);
    int deep = 0;
    for (int i = 0; i < frames; i++) {
        const float *p = s + i * 20 - width / 2;
        float cor[lag_limit + 1];
        int center = int(2000 / f[i] + .5f);
        int first = std::max(26, center - 9), end = std::min(64, center + 9);
        if (conf[i] < .14f || f[i] >= 60) {
            first = 26;
            end = 64;
        }
        for (int lag = first; lag <= end; lag++) {
            const float *a = p - lag / 2, *b = a + lag;
            auto [xx, yy, xy] = window_terms(a, b, width);
            cor[lag] = xy / std::sqrt(xx * yy + 1e-21f);
        }
        int best = 0;
        float peak = .33f;
        for (int k = first + 1; k < end; k++) {
            if (cor[k] <= cor[k - 1] || cor[k] < cor[k + 1])
                continue;
            if (cor[k] > peak)
                peak = cor[k], best = k;
        }
        if (!best)
            continue;
        float bend = 2 * peak - cor[best + 1] - cor[best - 1];
        float d = .5f * (cor[best + 1] - cor[best - 1]) / (bend + 1.e-15f);
        float hz = 2000 / (best + d * (1 + .53f * bend * (.25f - d * d)));
        cand[i] = {hz, peak};
        deep += hz < 55 && peak > .72f;
    }
    if (uncertain ? deep * 4 < 3 * frames : deep * 5 < frames)
        return;
    for (int i = 0; i < frames; i++) {
        auto v = cand[i];
        if (conf[i] < .05f && f[i] > 72.f)
            continue;
        if (v.hz < MinHz * .955f || v.hz > MaxHz || v.peak < .36f)
            continue;
        if (conf[i] > .6f && f[i] > 55.f && std::abs(v.hz / f[i] - .5f) < .04f)
            continue;
        float hz = v.hz;
        if (i > 0 && i + 1 < frames) {
            float a = cand[i - 1].hz, b = cand[i + 1].hz;
            if (std::abs(a - hz) < 1.5f && std::abs(b - hz) < 1.5f)
                hz += .24f * (a + b - 2 * hz);
        }
        f[i] = std::clamp(hz, MinHz, MaxHz);
        conf[i] = std::max(conf[i], std::min(.999f, v.peak));
    }
}
[[gnu::cold, gnu::noinline]] inline void verify_high(const float *x, int n, float *f, float *conf) {
    constexpr int width = 208;
    int frames = frame_count(n);
    for (int i = 0; i < frames; i++) {
        if (f[i] < 850 || conf[i] < .035f)
            continue;
        int center = int(2 * sample_rate / f[i] + .5f);
        const float *a =
            x + std::clamp(i * hop_length - width / 2 - center / 2, 0, n - width - center - 3);
        float cor[7];
        for (int k = 0; k < 7; k++) {
            const float *b = a + (center - 3 + k);
            auto [xx, yy, xy] = window_terms(a, b, width);
            cor[k] = xy / std::sqrt(xx * yy + 1e-21f);
        }
        int k = 1;
        for (int j = 2; j <= 5; j++)
            if (cor[j] > cor[k])
                k = j;
        if (cor[k] < .52f || cor[k] <= cor[k - 1] || cor[k] <= cor[k + 1])
            continue;
        float bend = 2 * cor[k] - cor[k + 1] - cor[k - 1];
        float d = .5f * (cor[k + 1] - cor[k - 1]) / (bend + 1.e-15f);
        float hz = 2 * sample_rate / (center - 3 + k + d * (1 + .53f * bend * (.25f - d * d)));
        if (hz < MinHz * .98f || hz > MaxHz * 1.04f || std::abs(hz / f[i] - 1) > .066f)
            continue;
        float w = std::clamp(2 * cor[k] - .82f, .25f, 1.f);
        f[i] = std::clamp(f[i] + w * (hz - f[i]), MinHz, MaxHz);
        conf[i] = std::max(conf[i], std::min(.999f, cor[k]));
    }
}
inline void verify_register(const float *x, int n, float *f, float *conf) {
    int m = frame_count(n), bass = 0, treble = 0, active = 0, low = 0;
    for (int i = 0; i < m; i++) {
        low += f[i] < 57 && conf[i] > .004f;
        if (conf[i] < .02f)
            continue;
        bass += f[i] < 57;
        treble += f[i] > 980;
        active++;
    }
    bool strong = bass * 5 >= m * 2 && bass * 5 >= active * 3;
    if (n >= 960 && (strong || low * 4 >= 3 * m))
        verify_low(x, n, f, conf, !strong);
    if (n >= 256 && treble * 8 >= m && treble * 3 >= active * 2)
        verify_high(x, n, f, conf);
}

[[gnu::noinline, gnu::cold]] inline bool diffuse_feedback(const float *x, int n, int lag) {
    constexpr int width = 2048;
    int radius = 1 + lag / 100;
    int end = n - width - lag - radius;
    if (end < 0)
        return false;
    int delay = 0;
    for (int i = 0;; i = std::min(i + width, end)) {
        float e = 0, near = 0;
#pragma omp simd reduction(+ : e, near)
        for (int j = i; j < i + width; ++j) {
            e += x[j] * x[j];
            near += x[j] * x[j + 1];
        }
        if (e < 1.e-15f || std::abs(near) > .32f * e)
            return false;
        float best = 0;
        int low = delay ? delay : lag - radius;
        int high = delay ? delay : lag + radius;
        for (int d = low; d <= high; ++d) {
            float corr = 0, power = 0;
#pragma omp simd reduction(+ : corr, power)
            for (int j = i; j < i + width; ++j) {
                corr += x[j] * x[j + d];
                power += x[j + d] * x[j + d];
            }
            float similarity = 2.f * corr / (e + power);
            if (similarity > best) {
                best = similarity;
                delay = d;
            }
        }
        if (best < .55f || best > .98f)
            return false;
        if (i == end)
            return true;
    }
}

[[gnu::noinline, gnu::cold]] inline bool random_resonance(const float *x, int n, const float *f,
                                                          const float *conf, int top, int h = 1,
                                                          double floor = 0) {
    constexpr int width = 256;
    int blocks = (n - 2 * h) / width;
    if (blocks < 40)
        return false;
    double peak_error = 0;
    double center = 0, motion = 0, peak = 0;
    double power = 0, squares = 0, xy = 0, yy = 0, slope = 0, fit = 0;
    double cross = 0, spread = 0, steps = 0, last = 0, before = 0;
    for (int i = 0; i < blocks; ++i) {
        float e = 0, q = 0, v = 0, s = 0;
#pragma omp simd reduction(+ : e, q, v, s)
        for (int k = 0; k < width; ++k) {
            int j = i * width + h + k;
            float a = x[j - h], b = x[j], c = x[j + h];
            float y = (a - b) + (c - b);
            e += b * b;
            q += b * y;
            v += y * y;
            s += (a - c) * (a - c);
        }
        if (e < 1.e-18f || (!i && v * e - q * q > .01f * s * e && v * e - q * q > .00025f * e * e))
            return false;
        double r = q / double(e);
        peak_error = std::max(peak_error, v - q * r);
        peak = std::max(peak, double(e));
        if (i)
            motion += std::abs(e - before);
        center += (i + .5) * e;
        power += e;
        squares += double(e) * e;
        xy += q;
        yy += v;
        slope += s;
        fit += r * q;
        cross += double(e) * q;
        spread += double(q) * q;
        steps += (r - last) * (r - last) * e * before / (e + before);
        last = r;
        before = e;
    }
    if (motion < 4 * peak)
        return false;
    if (h == 1 && peak_error * blocks > .00004 * slope) {
        if (yy - fit > .00015 * power || peak_error * blocks > 2.4 * (yy - fit))
            return false;
        float next = 0, current = 0, prev = 0;
        float coef = float(xy / power);
        for (int i = 1; i < n - 1; ++i) {
            float a = (x[i - 1] - x[i]) + (x[i + 1] - x[i]) - coef * x[i];
            next += a * prev;
            prev = a;
            current += a * a;
        }
        if (next > -.35f * current)
            return false;
        double white = current / (2 + (2 + coef) * (2 + coef));
        return random_resonance(x, n, f, conf, top, std::clamp(int(4000.f / f[top] + .5f), 2, 72),
                                white);
    }
    if (peak_error * blocks > std::min(.00004 * h * h, .008) * slope)
        return false;
    double mean = xy / power, residual = yy - mean * xy, drift = fit - mean * xy;
    double strong = spread - mean * (2 * cross - mean * squares);
    double coupling = cross - mean * squares;
    double base = power * power / blocks, variance = squares - base;
    if (!(residual < std::min(.00002 * h * h, .003) * slope && variance > .28 * base &&
          variance < 2 * base && drift > .003 * residual && drift < .72 * residual &&
          steps > .016 * drift && strong * power < .86 * drift * squares &&
          coupling * coupling < .5 * variance * strong &&
          std::abs(center - .5 * power * blocks) < .19 * power * blocks))
        return false;

    if (h > 1 && (variance < .56 * base || strong * power > .70 * drift * squares ||
                  drift < .21 * residual || steps * power > 1.15 * motion * drift))
        return false;

    if (h > 1) {
        float c = float(2 + mean), d = 2 + c * c;
        float left = 0;
        for (int i = 2 * h; i < n - 2 * h; ++i) {
            float a = x[i - 2 * h] + x[i + 2 * h] + d * x[i] - 2 * c * (x[i - h] + x[i + h]);
            left += a * a;
        }
        if (left > 1.09 * floor * (2 + 8 * c * c + d * d))
            return false;
    }

    for (int i = 0; i < frame_count(n); ++i)
        if (conf[i] > .30f && std::abs(f[i] - f[top]) > .09f * f[top])
            return false;

    constexpr int hop = width / 2;
    float scale = std::sqrt(power / slope);
    bool diffuse = false;
    for (int lag = hop; lag < std::min(12800, 2 * n / 3); lag += hop) {
        float real = 0, imag = 0, lhs = 0, rhs = 0;
        for (int j = h; j < n - lag - h; j += hop) {
            float a = x[j], b = (x[j + h] - x[j - h]) * scale;
            float c = x[j + lag], d = (x[j + lag + h] - x[j + lag - h]) * scale;
            real += a * c + b * d;
            imag += b * c - a * d;
            lhs += a * a + b * b;
            rhs += c * c + d * d;
        }
        float score = real * real + imag * imag;
        if (diffuse && score > (h > 1 ? .28f : .49f) * lhs * rhs)
            return false;
        if (score < (h > 1 ? .14f : .22f) * lhs * rhs)
            diffuse = true;
    }
    if (!diffuse || h == 1)
        return diffuse;
    constexpr int step = 64;
    float u = 0, v = 0;
    auto quad = [&](int i) { return (x[i + h] - x[i - h]) * scale; };
    for (int j = h; j + step < n - h; j += step) {
        u += x[j] * x[j + step] + quad(j) * quad(j + step);
        v += x[j] * quad(j + step) - quad(j) * x[j + step];
    }
    float norm = std::sqrt(u * u + v * v);
    if (!(norm > 0))
        return false;
    u /= norm;
    v /= norm;
    int end = n - step - h;
    std::vector<float> c(2 * (n / step + 1));
    int m = 0;
    for (int j = h + step; j < end; j += step) {
        c[m++] =
            (u * (x[j - step] + x[j + step]) + v * (quad(j + step) - quad(j - step)) - 2 * x[j]);
        c[m++] =
            (u * (quad(j - step) + quad(j + step)) + v * (x[j - step] - x[j + step]) - 2 * quad(j));
    }
    for (int lag = 40; lag < std::min(400, m / 2); lag += 8) {
        float real = 0, imag = 0, lhs = 0, rhs = 0;
        for (int j = 0; j < m - lag; j += 2) {
            float a = c[j], b = c[j + 1], p = c[j + lag], d = c[j + lag + 1];
            real += a * p + b * d;
            imag += b * p - a * d;
            lhs += a * a + b * b;
            rhs += p * p + d * d;
        }
        if (real * real + imag * imag > .12f * lhs * rhs)
            return false;
    }
    return true;
}

[[gnu::noinline]] inline void check_diffuse_noise(const float *x, int n, const float *f,
                                                  float *conf) {
    constexpr int width = 640;
    int windows = n / width;
    int frames = frame_count(n);
    int top = int(std::max_element(conf, conf + frames) - conf);
    if (n >= 3200 && conf[top] > .30f &&
        (diffuse_feedback(x, n, int(float(sample_rate) / f[top] + .5f)) ||
         random_resonance(x, n, f, conf, top))) {
        for (int i = 0; i < frames; ++i)
            conf[i] *= .25f;
        return;
    }
    if (windows < 10 || conf[top] > .8f)
        return;
    float sum = 0, squares = 0;
    for (int t = 0; t < windows; ++t) {
        float energy = 0;
#pragma omp simd reduction(+ : energy)
        for (int j = 0; j < width; ++j)
            energy += x[t * width + j] * x[t * width + j];
        sum += energy;
        squares += energy * energy;
    }
    if (squares * windows > 1.0324f * sum * sum)
        return;
    int supported = 0;
    for (int t = 0; t < frames; ++t) {
        if (conf[t] < .1f)
            continue;
        int lag = int(sample_rate / f[t] + .5f);
        const float *p = x + std::clamp(hop_length * t - (width + lag) / 2, 0, n - width - lag);
        auto [aa, bb, ab] = window_terms(p, p + lag, width);
        float norm = std::sqrt(aa * bb);
        if (ab > .26f * norm)
            ++supported;
        else
            supported = 0;
        if (ab > .52f * norm || supported >= 3)
            return;
    }
    for (int i = 0; i < frames; ++i)
        conf[i] *= .35f;
}

}

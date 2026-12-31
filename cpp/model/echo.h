#pragma once
#include "timing.h"
#include "kernels/echo.h"

namespace astra::AF_TARGET {

[[gnu::noinline]] inline int transient_echo(const float *p, int n, int &lag, float &gain) {
    struct Event {
        int pos;
        float amp;
    };
    Event events[80];
    int size = 0;
    float peak = 0, total = 0;
    constexpr int block = 256;
    float filtered[block];
    for (int start = 12; start + block + 12 <= n; start += block) {
        if (size == 80)
            return -1;
        int k = transient_peak(p + start, filtered, total);
        if (k < 0)
            return -1;
        float amp = filtered[k];
        peak = max(peak, std::abs(amp));
        if (std::abs(amp) < max(1e-7f, peak * .04f))
            continue;
        if (size > 0 && start + k < events[size - 1].pos + 24) {
            if (std::abs(amp) > std::abs(events[size - 1].amp))
                events[size - 1] = {start + k, amp};
        } else if (size < 80)
            events[size++] = {start + k, amp};
    }
    if (sq(peak) * n < 225 * total || size >= 80 || peak == 0)
        return -1;
    int most = 2;
    lag = 0;
    auto match = [&]() {
        const int before = most;
        for (int i = 0; i < size; i++) {
            if (std::abs(events[i].amp) < .05f * peak)
                continue;
            for (int j = i + 1; j < size; j++) {
                int d = events[j].pos - events[i].pos;
                float r = events[j].amp / events[i].amp;
                if (d < 768 || d > 10752 || r < .19f || r > .82f)
                    continue;
                int count = 0;
                for (int a = 0, b = 0; a < size; a++) {
                    while (b < size && events[b].pos < events[a].pos + d)
                        b++;
                    if (b < size && events[b].pos == events[a].pos + d &&
                        std::abs(events[b].amp - r * events[a].amp) <
                            .025f * std::abs(events[a].amp))
                        count++;
                }
                if (count > most) {
                    most = count;
                    lag = d;
                    gain = r;
                }
            }
        }
        if (most == before)
            return 0;
        for (int div : {3, 2}) {
            if (lag % div || lag / div < 768)
                continue;
            float g = div == 2 ? std::sqrt(gain) : std::cbrt(gain);
            int pairs = 0;
            for (int a = 0, b = 0; a < size; a++) {
                while (b < size && events[b].pos < events[a].pos + lag / div)
                    b++;
                if (b < size && events[b].pos == events[a].pos + lag / div &&
                    std::abs(events[b].amp - g * events[a].amp) < .026f * std::abs(events[a].amp))
                    pairs++;
            }
            if (pairs >= 3 && pairs * 3 >= most) {
                lag /= div;
                gain = g;
                break;
            }
        }
        float gains[80];
        int accepted = 0;
        for (int a = 0, b = 0; a < size; a++) {
            while (b < size && events[b].pos < events[a].pos + lag)
                b++;
            if (b < size && events[b].pos == events[a].pos + lag &&
                std::abs(events[b].amp - gain * events[a].amp) < .028f * std::abs(events[a].amp)) {
                float ratio = events[b].amp / events[a].amp;
                int j = accepted++;
                while (j && gains[j - 1] > ratio) {
                    gains[j] = gains[j - 1];
                    --j;
                }
                gains[j] = ratio;
            }
        }
        if (accepted) {
            gain = .5f * (gains[accepted / 2] + gains[(accepted - 1) / 2]);
        }
        for (int j = 0; j < size; j++)
            for (int i = 0; i < j; i++)
                if (events[j].pos - events[i].pos == 2 * lag &&
                    std::abs(events[j].amp - sq(gain) * events[i].amp) <
                        .025f * std::abs(events[i].amp))
                    return 2;
        return 1;
    };
    int kind = match();
    std::reverse(events, events + size);
    for (int i = 0; i < size; i++)
        events[i].pos = n - 1 - events[i].pos;
    if (int opposite = match()) {
        kind = opposite;
        lag = -lag;
    }
    return kind;
}

struct Echo {
    int lag;
    float gain;
    bool feedback;

    void cancel(const float *x, float *pcm, int n) const {
        int begin = max(0, lag), end = min(n, n + lag);
        if (pcm != x) {
            std::copy_n(x, begin, pcm);
            std::copy_n(x + end, n - end, pcm + end);
        }
        const float *delayed = feedback ? x : pcm;
        if ((lag < 0) != feedback) {
            for (int i = end - 1; i >= begin; --i)
                pcm[i] = x[i] - gain * delayed[i - lag];
        } else {
            for (int i = begin; i < end; ++i)
                pcm[i] = x[i] - gain * delayed[i - lag];
        }
    }
};

[[gnu::noinline]] inline Echo detect_echo(const float *x, int n, Team &team) {
    if (n < echo_min_samples)
        return {};
    constexpr int rate = 8, start = 96, limit = 1344;
    int length = min(n / rate, 6144), end = min(limit, length / 3);
    const float *p = x + (n - length * rate) / 2;
    length = length / 32 * 32;
    if (silent_span(p, length * rate))
        return {};
    alignas(64) float val[limit] = {};
    float energy = sparse_lags(p, length, end, val, team);
    int lag = 0;
    float peak = .11f * energy, power = eps;
    for (int d = start; d < end; d++) {
        if (val[d] > peak)
            peak = val[d], lag = d;
        power += val[d] * val[d];
    }
    if (power > .0046f * energy * energy * (end - start) &&
        power < .11f * energy * energy * (end - start)) {
        int d = 0;
        float g = 0;
        int kind = transient_echo(p, length * rate, d, g);
        if (kind == 0)
            return {};
        if (kind > 0)
            return {d, g, kind == 2};
    }
    if (!lag || peak * peak * (end - start) < power * 13.f)
        return {};
    for (int i = -14; i <= 14; i++)
        if (std::abs(i) > 2 && lag + i < end && val[lag + i] > .92f * peak)
            return {};
    int offset = refine_lag(p, length, lag);
    if (!offset)
        return {};
    EchoMatch matches[6];
    const int block = (n - offset - 1) / 6;
    team.ranges(6, 1, [&](int first, int end, int) {
        for (int j = first; j < end; j++)
            matches[j] = echo_match(x, offset, block, j);
    });
    float numerator = 0, denominator = eps;
    int ok = 0;
    for (const auto &[xx, xy, yy] : matches) {
        numerator += xy;
        denominator += xx;
        ok += xy > .11f * std::sqrt(xx * yy);
    }
    float gain = numerator / denominator;
    if (ok < 4 || gain < .19f || gain > .74f)
        return {};
    float second = 0;
#pragma omp simd reduction(+ : second)
    for (int i = 1; i < n - 2 * offset; i += 4)
        second += (x[i] - x[i - 1]) * (x[i + 2 * offset] - x[i + 2 * offset - 1]);
    bool repeating = second > .44f * gain * numerator;
    if (!repeating)
        gain = min(.80f, 2 * gain / (1 + std::sqrt(max(0.f, 1 - 4 * sq(gain)))));
    float balance = 0, support = 0;
    for (int start = 1; start + 256 <= n - offset; start += 256) {
        float xx = 0, yy = 0, xy = 0;
#pragma omp simd reduction(+ : xx, yy, xy)
        for (int i = start; i < start + 256; i++) {
            float u = x[i] - x[i - 1], v = x[i + offset] - x[i + offset - 1];
            xx += u * u;
            yy += v * v;
            xy += u * v;
        }
        if (xy > 0) {
            float weight = sq(xy) / (xx * yy + 1.e-20f);
            balance += weight * (xx - yy) / (xx + yy + 1.e-12f);
            support += weight;
        }
    }
    if (std::abs(balance) <= .12f * support)
        return {};
    if (balance < 0)
        offset = -offset;
    return {offset, gain, repeating};
}

}

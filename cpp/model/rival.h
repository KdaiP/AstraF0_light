#pragma once
#include "kernels/peaks.h"

namespace astra::AF_TARGET {
[[gnu::noinline]] static void resolve_duet(const float *x, int n, float *hz, const float *c, int m,
                                           const float *raw, float *tmp) {
    const float *other = raw + 3 * m, *delta = other + m;
    float coherence = 0;
    int pairs = 0;
    for (int i = 0; i < m; ++i) {
        tmp[i] = 0;
        if (other[i] > 0 && c[i] > .30f) {
            float z = support_gap(hz, raw, m, i, other[i]);
            float p = recurrence(x, n, i, hz[i]);
            float q = recurrence(x, n, i, other[i]);
            coherence += p;
            coherence += q;
            float r = q - p;
            tmp[i] = 1.94439948e+00f * z + 6.83106041e+00f * r + -1.00000000e+00f * delta[i];
            ++pairs;
        }
    }
    if (coherence < .60f * pairs)
        return;
    float margin = -1.e6f, prev = 0, alt = 0;
    for (int i = 0; i < m; ++i) {
        bool voiced = c[i] > .30f;
        if (!voiced)
            prev = alt = 0;
        int trace = 0;
        float score[2];
        for (int k = 1; k >= 0; --k) {
            float f = k ? other[i] : hz[i];
            auto support = [&](float g) { return std::abs(f - g) < .035f * (f + g) ? 1.2f : 0.f; };
            float a = support(prev), b = margin + support(alt);
            trace = 2 * trace + (b > a);
            score[k] = std::max(a, b);
        }
        prev = voiced ? hz[i] : 0.f;
        alt = voiced ? other[i] : 0.f;
        margin = alt ? tmp[i] + score[1] - score[0] : -1.e6f;
        tmp[i] = float(trace);
    }
    bool use = margin > 0;
    for (int i = m - 1; i >= 0; --i) {
        if (use)
            hz[i] = other[i];
        use = (int(tmp[i]) & (use ? 2 : 1)) != 0;
    }
}

}

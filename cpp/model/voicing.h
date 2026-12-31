#pragma once
#include "kernels/common.h"

namespace astra::AF_TARGET {
static bool smooth_voicing(const float *hz, float *confidence, int count, float *scratch,
                           float scene, const float *raw) {
    float strong = 0, total = 0;
    for (int i = 0; i < count; ++i) {
        float p = confidence[i];
        strong += p * p * p;
        total += p;
    }
    float clarity = strong / (total + .01f);
    float cost = 0.58f + 1.4f * std::clamp((0.198f - clarity) * 7.f, 0.f, 1.f);
    constexpr float thresholdOdds = 3.f / 7.f;
    float bias = ln(thresholdOdds * cost);
    float low = std::clamp((.22f - clarity) * 6.f, 0.f, 1.f);
    float clean = std::clamp((clarity - .25f) * 3.8f, 0.f, 1.f);
    int sustain = 0;
    for (int i = 6; i + 6 < count; i++)
        if (confidence[i] > .25f && std::abs(hz[i] - hz[i - 6]) < .03f * hz[i] &&
            std::abs(hz[i] - hz[i + 6]) < .03f * hz[i])
            ++sustain;
    float notes = std::clamp((float(sustain) / count - .035f) * 9.f, 0.f, 1.f);
    float confident = std::clamp((-scene - 1.2f) * 0.48f, 0.f, 1.f);
    float context = std::clamp((count - 180) * .0025f, 0.f, 1.f) * confident;
    float song = context * std::clamp(1.3f - clarity * 3, 0.f, 1.f);
    bias += 0.06f + 0.06f * low - 0.06f * clean - 1.42f * song * notes;
    float *local = scratch, *left = scratch + count;
    for (int i = 0; i < count; i++) {
        local[i] = raw[i] - bias;
        if (i > 0 && i < count - 1) {
            float a = std::abs(hz[i] - hz[i - 1]) / hz[i], b = std::abs(hz[i] - hz[i + 1]) / hz[i];
            float support = std::min(1.f, confidence[i - 1] + confidence[i + 1]);
            if (song > 0 && i >= 3 && i + 3 < count) {
                float path = 0;
                if (std::abs(hz[i - 3] - hz[i]) < .06f * hz[i])
                    path += confidence[i - 3];
                if (std::abs(hz[i + 3] - hz[i]) < .06f * hz[i])
                    path += confidence[i + 3];
                local[i] += song * 1.3f * (std::min(1.f, path * 2.f) - 0.38f);
            }
            if (a + b < .1f)
                local[i] += 0.13f * support + 0.4f * song;
            else if (a > .15f && b > .15f)
                local[i] -= 1.5f * support;
        }
    }
    auto update = [](float prior, float evidence) {
        return std::clamp(prior + std::clamp(evidence, -1.5f, 1.75f), -1.22f, 1.22f);
    };
    float prior = 0;
    for (int i = 0; i < count; i++) {
        left[i] = prior;
        prior = update(prior, local[i]);
    }
    prior = 0;
    for (int i = count - 1; i >= 0; --i) {
        float score = local[i] + 0.44f * (prior + left[i]);
        prior = update(prior, local[i]);
        confidence[i] = score * .72f;
    }
    return context > .78f && notes > .42f;
}

static void stabilize(float *hz, float *c, int n) {
    int clear = 0;
    for (int i = 0; i < n; ++i)
        clear += c[i] > .58f;
    float weak = 0.44f * std::clamp((0.63f - float(clear) / n) * 5.f, 0.f, 1.f);
    if (weak > 0)
        for (int i = 2; i + 2 < n; ++i) {
            if (c[i] > .60f || c[i] < .18f)
                continue;
            float d = (std::abs(hz[i - 2] - hz[i]) + std::abs(hz[i + 2] - hz[i])) / hz[i];
            c[i] *= 1.f + weak * std::clamp(1.f - 8.f * d, -.2f, 1.f);
        }

    for (int i = 1; i < n; ++i) {
        if (c[i] > .30f || c[i - 1] <= .30f)
            continue;
        int j = i;
        while (j < n && c[j] <= .30f)
            ++j;
        if (j == n)
            break;
        if (j - i <= 8 && std::abs(hz[i - 1] - hz[j]) < .09f * hz[j]) {
            float support = 0;
            for (int k = i; k < j; ++k) {
                float base = hz[i - 1] + (hz[j] - hz[i - 1]) * float(k - i + 1) / (j - i + 1);
                if (std::abs(hz[k] - base) < .09f * base)
                    support += std::min(.27f, c[k]);
            }
            if (support > .125f * (j - i)) {
                for (int k = i; k < j; ++k) {
                    float base = hz[i - 1] + (hz[j] - hz[i - 1]) * float(k - i + 1) / (j - i + 1);
                    if (std::abs(hz[k] - base) > .05f * base)
                        hz[k] = base;
                    c[k] = .32f + .20f * c[k];
                }
            }
        }
        i = j;
    }
    for (int i = 0; i < n; ++i) {
        if (c[i] <= .30f)
            continue;
        int j = i;
        float peak = 0;
        while (j < n && c[j] > .30f) {
            peak = std::max(peak, c[j]);
            ++j;
        }
        if (j - i <= 4 && peak < 0.54f && i > 0 && j < n)
            for (int k = i; k < j; ++k)
                c[k] *= .28f / 0.54f;
        i = j;
    }
}

}

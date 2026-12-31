#include "weights.h"
#include "auxiliary.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace astra {
namespace {

#include "weights.inc"

struct Reader {
    WeightLayout layout;
    Tile *next;
    const Tile *source = matrices;
    const uint8_t *p = packed;

    template <class T> void read(T &out) {
        std::memcpy(&out, p, sizeof(out));
        p += sizeof(out);
    }

    template <class T> T word() {
        T out;
        read(out);
        return out;
    }
    void floats(float *values, int n) {
        for (int i = 0; i < n; i++) {
            uint32_t value = uint32_t(word<uint16_t>()) << 16;
            std::memcpy(values + i, &value, 4);
        }
    }

    template <int K, int C> void dense(Dense<K, C> &w) {
        read(w.correction);
        if (layout == embedded_layout) {
            w.blocks = source;
        } else {
            std::memcpy(next, source, w.storage(embedded_layout) * sizeof(Tile));
            w.pack(layout, next, embedded_layout);
            next += w.storage(layout);
        }
        source += w.storage(embedded_layout);
        constexpr int cols = C == M ? N : C;
        floats(w.scale, cols);
        floats(w.bias, cols);
        std::fill(w.scale + cols, w.scale + C, 0.f);
        std::fill(w.bias + cols, w.bias + C, -50.f);
    }

    void layer(Layer &l) {
        int8_t taps[31][D];
        float scale[D];
        read(taps);
        floats(scale, D);
        floats(l.bias, D);
        for (int i = 0; i < 31; i++)
            for (int j = 0; j < D; j++)
                l.filter[i][j] = taps[i][j] * scale[j];
        dense(l.first);
        dense(l.second);
        dense(l.last);
    }
};

}

DirectionWeights::Filters::Filters() {
    auto expand = [](const auto &src, const float *scale, auto &out) {
        for (size_t i = 0; i < sizeof(src) / sizeof(src[0]); ++i)
            out[i] = src[i] * scale[i % 16];
    };
    expand(weights0, scale0, first);
    expand(weights1, scale1, second);
    expand(weights2, scale2, last);
}

const DirectionWeights::Filters &DirectionWeights::expanded() {
    static const Filters filters;
    return filters;
}

Weights::Weights(WeightLayout layout) {
    static_assert(sizeof(matrices) == sizeof(Storage<WeightLayout::Standard>));
    Reader r{layout, nullptr};
    if (layout != embedded_layout) {
        if (layout == WeightLayout::Sse2) {
            words.reset(new Storage<WeightLayout::Sse2>);
            r.next = words->data;
        } else {
            bytes.reset(new Storage<WeightLayout::Standard>);
            r.next = bytes->data;
        }
    }
    r.read(filters);
    r.read(offset);
    r.dense(proj);
    r.floats(norm.gamma, D);
    r.floats(norm.beta, D);
    for (auto &l : low)
        r.layer(l);
    for (auto &row : up)
        r.floats(row, D);
    r.floats(ub, D);
    for (auto &l : high)
        r.layer(l);
    r.floats(end.gamma, D);
    r.floats(end.beta, D);
    r.dense(head);
    for (int j = 0; j < N; j++)
        hz[j] = FirstHz * std::pow(LastHz / FirstHz, double(j) / (N - 1));
}

const Weights &weights(WeightLayout layout) {
    static const Weights model(layout);
    return model;
}

}

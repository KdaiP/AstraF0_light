#pragma once

#include <cstdint>
#include <cstring>
#include <memory>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace astra {

constexpr double FirstHz = 32.7, LastHz = 1975.5;
constexpr float MinHz = float(FirstHz), MaxHz = float(LastHz);
constexpr int D = 160;
constexpr int N = 360;
constexpr int M = 384;

using Tile = int8_t[16][4];
enum class WeightLayout { Standard, I8mm, Sse2, Alternating };

#if defined(__SSE2__) || defined(_M_X64)
inline void balance_pairs(Tile *tiles, int32_t *correction, int count) {
    __m128i sums[4] = {};
    for (int k = 0; k < count; ++k) {
        auto row = reinterpret_cast<__m128i *>(tiles[k]);
        for (int j = 0; j < 4; ++j) {
            auto w = _mm_load_si128(row + j);
            auto odd = _mm_srai_epi16(w, 8);
            sums[j] = _mm_add_epi32(sums[j], _mm_madd_epi16(odd, _mm_set1_epi16(1)));
            _mm_store_si128(row + j, _mm_sub_epi16(w, _mm_slli_epi16(odd, 9)));
        }
    }
    auto dst = reinterpret_cast<__m128i *>(correction);
    for (int j = 0; j < 4; ++j) {
        auto delta = _mm_sub_epi32(_mm_slli_epi32(sums[j], 8), sums[j]);
        _mm_store_si128(dst + j, _mm_add_epi32(_mm_load_si128(dst + j), delta));
    }
}
#endif

template <int K, int C> struct alignas(64) Dense {
    static constexpr int guard = ((64 - K % 64) % 64) / 4;
    static constexpr int tiles = C / 16 * (K / 4);
    static constexpr int storage(WeightLayout layout) {
        return layout == WeightLayout::Sse2 ? 2 * tiles : tiles + guard;
    }
    static_assert(C % 16 == 0);
    alignas(64) int32_t correction[C];
    float scale[C], bias[C];
    const Tile *blocks;

    void pack(WeightLayout layout, Tile *data,
              [[maybe_unused]] WeightLayout from = WeightLayout::Standard) {
        blocks = data;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(__SSE2__) || defined(_M_X64)
        if ((layout == WeightLayout::Alternating) != (from == WeightLayout::Alternating))
            for (int j = 0; j < C; j += 16)
                balance_pairs(data + j / 16 * (K / 4), correction + j, K / 4);
#endif
        if (layout == WeightLayout::Sse2) {
            for (int t = tiles - 1; t >= 0; --t) {
                int16_t pair[2][16][2];
                for (int h = 0; h < 2; ++h)
                    for (int j = 0; j < 16; ++j) {
                        pair[h][j][0] = blocks[t][j][h];
                        pair[h][j][1] = blocks[t][j][h + 2];
                    }
                std::memcpy(data + 2 * t, pair, sizeof(pair));
            }
        }
#elif defined(__aarch64__) || defined(_M_ARM64)
        static_assert(K % 8 == 0);
        if (layout == WeightLayout::I8mm) {
            for (int t = 0; t < tiles; t += 2) {
                Tile pair[2];
                for (int j = 0; j < 16; ++j)
                    for (int h = 0; h < 2; ++h)
                        std::memcpy(pair[j / 8][2 * (j % 8) + h], blocks[t + h][j], 4);
                std::memcpy(data + t, pair, sizeof(pair));
            }
        }
#else
        (void)layout;
#endif
    }
};

struct Norm {
    float gamma[D], beta[D];
};

struct Layer {
    float filter[31][D], bias[D];
    Dense<D, 2 * D> first, second;
    Dense<D, D> last;
};

struct Weights {
    float filters[8][15], offset[8];
    Dense<512, D> proj;
    Norm norm;
    Layer low[4];
    float up[4][D], ub[D];
    Layer high[3];
    Norm end;
    Dense<D, M> head;
    float hz[N];

    explicit Weights(WeightLayout layout);

  private:
    template <WeightLayout layout> struct alignas(64) Storage {
        static constexpr int layer = decltype(Layer::first)::storage(layout) +
                                     decltype(Layer::second)::storage(layout) +
                                     decltype(Layer::last)::storage(layout);
        Tile data[decltype(proj)::storage(layout) + decltype(head)::storage(layout) +
                  (sizeof(low) + sizeof(high)) / sizeof(Layer) * layer];
    };
    std::unique_ptr<Storage<WeightLayout::Standard>> bytes;
    std::unique_ptr<Storage<WeightLayout::Sse2>> words;
};

const Weights &weights(WeightLayout layout = WeightLayout::Standard);

}

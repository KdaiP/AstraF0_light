#pragma once
#include "inference.h"

namespace astra::AF_DSP::signal {
SignalPeak scan_samples(Audio input, size_t start, size_t n, uint32_t first);
void convert(Audio input, size_t offset, int n, float scale, Team &team, float *out);
bool prepare(const float *&x, int n, float *pitch, float *confidence, Window &window, Team &team);
const float *remove_bias(const float *x, int n, Team &team, float *buffer);
int spectra(const float *x, int n, float *out, float *pcm, Team &team, float *scratch, int stride);
void short_spectra(const ShortBatch &batch, const float *const *audio, const int *high,
                   float *reflected, float *mel, float *scratch, Team &team);

int decode_peaks(const float *logits, const float *hz, float *f, float *c, float *l, int m,
                 bool reverse, int i, int active, int size);
struct Voicing {
    float scene;
    bool melodic;
};
Voicing classify(float *f, float *c, int m, bool reverse, float *h, float *l, Team &team);
void refine(const float *x, int n, float *f, float *c, int m, int rivals, Voicing state, float *l);
void correct(const float *x, int n, float *pitch, float *confidence, Team &team, float *scratch);
}

namespace astra::AF_TARGET {
namespace dsp = ::astra::AF_DSP::signal;
}

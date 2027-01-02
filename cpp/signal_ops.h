#pragma once
#include "inference.h"

namespace astra::AF_DSP::signal {
SignalPeak scan_samples(Audio input, size_t start, size_t n, uint32_t first);
const float *samples(Audio input, size_t offset, int n, float scale, Team &team, float *out);
int spectra(const float *x, int n, float *out, Team &team, float *scratch, int stride);
void short_spectra(const ShortBatch &batch, const int *high, float *mel, float *reflected,
                   float *scratch);
}

namespace astra::AF_TARGET {
namespace dsp = ::astra::AF_DSP::signal;
}

#pragma once
#include "audio.h"

namespace astra {
struct BatchWorker;
using Predict = int(Audio, float, float *, float *, BatchWorker *);
struct Backend {
    const char *name;
    Predict *predict;
    static constexpr int max_pack_frames = 16;
    int pack_frames = 6;
};

#if defined(AF_X86) || defined(__AVX2__)
bool has_f16c();
#endif

namespace baseline {
Predict predict;
}
namespace ssse3 {
Predict predict;
}
namespace avx2 {
Predict predict;
}
namespace avxvnni {
Predict predict;
}
namespace avx512bw {
Predict predict;
}
namespace avx512 {
Predict predict;
}
namespace amx {
Predict predict;
}
namespace dotprod {
Predict predict;
}
namespace i8mm {
Predict predict;
}

}

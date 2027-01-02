#pragma once
#include "activation.h"
#ifdef AF_WIDE
#include "wide.h"
#else
#include "dense.h"
#endif

namespace astra::AF_TARGET {
#ifdef AF_WIDE
constexpr int gate_rows = ProjectionRows;
constexpr int gate_workspace(int) {
    return 0;
}
#else
#ifdef AF_VECTOR_OPS
constexpr int gate_rows = Batch;
#else
constexpr int gate_rows = Rows;
#endif
constexpr int gate_workspace(int rows) {
    return 2 * rows * D;
}
#endif

inline void gated(const Dense<D, 2 * D> &w, float *v, int rows, [[maybe_unused]] float *tmp) {
#ifdef AF_WIDE
    wide_project<true>(w, v, v, rows, false);
#else
    project(w, v, tmp, rows);
    for (int i = 0; i < rows; i++, tmp += 2 * D, v += D)
        activate<D, true>(v, tmp + D, tmp);
#endif
}
}

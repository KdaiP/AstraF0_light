#pragma once
#include "backend.h"

namespace astra::batch {
int execute(const Backend &kernel, const astraf0_clip *clips, size_t count, float threshold,
            size_t &failed);
}

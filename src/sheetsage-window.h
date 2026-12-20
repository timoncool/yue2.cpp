#pragma once

#include <algorithm>

static inline double ss2_next_window_start(double accepted, double overlap, double lookahead) {
    return std::max(0.0, accepted - (overlap - lookahead));
}

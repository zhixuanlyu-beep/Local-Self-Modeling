#pragma once
#include <cstdint>

struct Sequence {
    uint64_t seed, ordinal = 0;
    int next(int degree) {
        uint64_t remainder = (UINT64_MAX % degree + 1) % degree;
        for (;;) {
            uint64_t x = seed + (++ordinal)*11400714819323198485ULL;
            x ^= x >> 30;
            x *= 13787848793156543929ULL;
            x ^= x >> 27;
            x *= 10723151780598845931ULL;
            x ^= x >> 31;
            if (x >= remainder) return x % degree;
        }
    }
};

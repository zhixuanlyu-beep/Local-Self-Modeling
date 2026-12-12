#pragma once
#include <cstdint>

struct Noise {
    uint64_t state;
    uint64_t draw() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    template<int N> int edit() {
        constexpr uint64_t degree = N*(2*N+10)+4*(N-1);
        uint64_t x;
        do { x = draw(); } while (x < -degree % degree);
        return x % degree;
    }
};

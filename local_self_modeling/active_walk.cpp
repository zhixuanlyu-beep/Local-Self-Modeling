// Binary stdin: proposed edit ordinals. stdout: one receipt count per tested
// proposal followed by the retained cells (a,b,lut) and four output indices.
#include "active_program.hpp"
#include <iostream>

template<int N> int run() {
    Program<N> current;
    int best = current.score();
    int move;
    while ((move = std::cin.get()) != EOF) {
        if (move >= N*(2*N+10)+4*(N-1)) return 2;
        auto proposed = current;
        proposed.edit(move);
        int value = proposed.score();
        std::cout.put(value);
        if (value >= best) {
            current = proposed;
            best = value;
        }
        if (best == 16) break;
    }
    for (auto value : current.code) std::cout.put(value);
    return 0;
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    switch (std::cin.get()) {
        case 5: return run<5>();
        case 8: return run<8>();
        default: return 2;
    }
}

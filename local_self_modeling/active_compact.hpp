#pragma once
#include <array>

struct Compact {
    std::array<int,4> changes{};

    static int limit(int arm) {
        return arm==11 ? 1 : arm==16 ? 13 : 3;
    }

    static bool allowed(int arm, int edge, bool down, int draw) {
        int e=0;
        if (arm==11 && down) e=12;
        if (arm==13 || (arm==12 && down) || (arm==14 && !down)) e=edge*6;
        if (arm==16 && edge>1) e=edge-1;
        return !(draw & ((1<<e)-1));
    }

    void step(int arm, int& level, bool down, int draw) {
        int edge=level-int(down);
        if (edge>=limit(arm)) return;
        ++changes[down];
        if (allowed(arm,edge,down,draw)) {
            ++changes[2+down];
            level+=down ? -1 : 1;
        }
    }
};

#pragma once
#include <array>
#include <cstdio>

using Byte = unsigned char;
using State = std::array<Byte, 12>;
struct Cell {
    int left, right, code;
    Byte read(const State& state) const {
        int x = state[left], y = state[right];
        return ((code & 1) ? ~x & ~y : 0) | ((code & 2) ? ~x & y : 0) |
               ((code & 4) ? x & ~y : 0) | ((code & 8) ? x & y : 0);
    }
};
struct Machine {
    Cell nodes[8]{};
    int selectors[4]{};

    State step(int n, const State& inputs) const {
        State next{};
        for (int k=0; k<n; ++k) next[k+4] = nodes[k].read(inputs);
        return next;
    }

    static int spread(unsigned word) {
        word = (word | word << 4) & 0x0f0f;
        word = (word | word << 2) & 0x3333;
        return (word | word << 1) & 0x5555;
    }

    int response(int n, int& early, int& published, int* gate = nullptr) const {
        State cold{};
        cold[1] = 0x0f; // probe 0 with command 0
        State first = step(n, cold);
        const int released = selectors[2]+4;
        int mask = first[released];
        int addr = first[selectors[0]+4];
        int body = (addr & 0xcc) | (~addr & 0xf0);
        first[1] = 255 ^ body ^ first[selectors[1]+4];
        State frozen = step(n, first);
        for (int k=4; k<n+4; ++k)
            frozen[k] ^= mask & (frozen[k] ^ first[k]);
        int valid = frozen[released];
        early = spread(mask)*3;
        published = spread(valid)*3;
        if (!valid) return 0;
        frozen[2] = 0xaa;
        State next = step(n, frozen);
        next[2] = 0xaa;
        State last = step(n, next);
        if (gate) *gate = 3*spread(last[selectors[0]+4]);
        int effect = (0x55 & 0xf0) | (0xaa & 0xcc);
        auto output = nodes[selectors[3]];
        int zero = output.read(last);
        last[3] = 255;
        int one = output.read(last);
        return spread(valid & ~(zero ^ effect)) + 2*spread(valid & (one ^ effect));
    }

    int test(int n) const {
        int early, published;
        return __builtin_popcount(response(n, early, published));
    }
};

struct Edit {
    int index, field, option;
    void apply(Machine& m) const {
        if (field == 2) {
            m.nodes[index].code ^= 1 << option;
            return;
        }
        int& value = field == 3 ? m.selectors[index] :
                     (field == 0 ? m.nodes[index].left : m.nodes[index].right);
        int ordinal = option;
        if (value <= ordinal) ++ordinal;
        value = ordinal;
    }
};

int alternatives(int n, Edit* edits) {
    int count = 0;
    for (int k=0; k<n; ++k)
        for (int field=0; field<3; ++field)
            for (int alt=0; alt<(field == 2 ? 4 : n+3); ++alt)
                edits[count++] = {k,field,alt};
    for (int k=0; k<4; ++k)
        for (int alt=0; alt<n-1; ++alt)
            edits[count++] = {k,3,alt};
    return count;
}

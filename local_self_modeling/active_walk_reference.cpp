// Independent interpreter. One byte represents eight (body, query) pairs.
// Evaluate goal zero and goal one separately after both query ticks.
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

    int test(int n) const {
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
        if (!valid) return 0;
        frozen[2] = 0xaa;
        State next = step(n, frozen);
        next[2] = 0xaa;
        State last = step(n, next);
        int effect = (0x55 & 0xf0) | (0xaa & 0xcc);
        auto output = nodes[selectors[3]];
        int zero = output.read(last);
        last[3] = 255;
        int one = output.read(last);
        return __builtin_popcount(valid & ~(zero ^ effect)) + __builtin_popcount(valid & (one ^ effect));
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

int main() {
    int n = getchar();
    if (n != 5 && n != 8) return 2;
    Edit edits[256];
    int count = 0;
    for (int k=0; k<n; ++k)
        for (int field=0; field<3; ++field)
            for (int alt=0; alt<(field == 2 ? 4 : n+3); ++alt)
                edits[count++] = {k,field,alt};
    for (int k=0; k<4; ++k)
        for (int alt=0; alt<n-1; ++alt)
            edits[count++] = {k,3,alt};
    Machine machine{};
    int score = 0;
    for (int edit; score < 16 && (edit=getchar()) != EOF;) {
        if (edit >= count) return 2;
        Machine old = machine;
        edits[edit].apply(machine);
        int trial = machine.test(n);
        putchar(trial);
        if (trial < score) machine = old;
        else score = trial;
    }
    for (int k=0; k<n; ++k) {
        putchar(machine.nodes[k].left);
        putchar(machine.nodes[k].right);
        putchar(machine.nodes[k].code);
    }
    for (int value : machine.selectors) putchar(value);
}

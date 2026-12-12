#include "active_program.hpp"
#include "active_noise.hpp"
#include <cstdlib>
#include <cstdio>

enum Rule { internal, low, internal_bypass, high_bypass, total, sticky, inverse, random_pair };

template<int N> int simulate(int rule, Noise changes, int limit) {
    Noise clock{changes.state ^ 0xd1b54a32d192ed03ULL};
    Program<N> incumbent;
    int saved=0, latch=0, probes=0, missed=0, edits=0;
    int bypassed=0, partial=0, high_effect=0, low_effect=0;
    for (int step=0; step<limit; ++step) {
        auto trial = incumbent;
        int id = changes.edit<N>();
        trial.edit(id);
        int gate=0;
        int mask=trial.receipts(probes, missed, &gate);
        int chosen=mask & gate;
        putchar(id);
        for (int v : {mask, chosen}) { putchar(v & 255); putchar(v >> 8); }
        int selected = chosen;
        if (rule==inverse) selected = mask & ~gate;
        if (rule==random_pair) {
            int flags = clock.draw() & 255;
            selected = 0;
            for (int pair=0; pair<8; ++pair)
                if (flags & (1<<pair)) selected |= mask & (3<<(2*pair));
        }
        bool bypass=(rule==internal_bypass || rule==high_bypass) && !(clock.draw() & 4095);
        bool veto=latch & ~mask;
        bool keep=rule==total ? __builtin_popcount(mask)>=__builtin_popcount(saved) : bypass || !veto;
        if (rule!=total) {
            bypassed += bypass && veto;
            partial += latch && latch!=saved;
            high_effect += keep && !bypass && (saved & ~mask);
            low_effect += !keep;
        }
        if (keep) {
            incumbent=trial;
            ++edits;
            saved=mask;
            if (rule>=sticky) latch |= selected;
            else latch=rule==high_bypass ? mask : (rule==low || rule==total ? 0 : chosen);
        }
        if (mask==65535) break;
    }
    for (auto v : incumbent.code) putchar(v);
    for (int v : {probes, missed, edits, bypassed, partial, high_effect, low_effect})
        for (int i=0; i<32; i+=8) putchar((v >> i) & 255);
    return 0;
}

int main(int argc, char** argv) {
    if (argc!=5) return 2;
    int n=atoi(argv[1]), rule=atoi(argv[2]), limit=atoi(argv[4]);
    Noise changes{strtoull(argv[3], nullptr, 10)};
    if (rule<0 || rule>random_pair || limit<1 || limit>262144) return 2;
    if (n==5) return simulate<5>(rule, changes, limit);
    if (n==8) return simulate<8>(rule, changes, limit);
    return 2;
}

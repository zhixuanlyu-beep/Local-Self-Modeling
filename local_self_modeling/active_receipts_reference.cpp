// Reference engine. Replay all sixteen possible contexts in parallel,
// selecting only the requested pulse for immediate updates.
#include "active_machine.hpp"
#include <cstdlib>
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

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    int n=atoi(argv[1]), policy=atoi(argv[2]), budget=atoi(argv[4]);
    if ((n!=5 && n!=8) || policy<0 || policy>2 || budget<16 || budget>4194304 || budget%16) return 2;
    Sequence sequence{strtoull(argv[3], nullptr, 10)};
    Edit edits[256];
    const int degree = alternatives(n, edits);
    Machine machine{};
    int accepted=0, proposals=0, early_actions=0, deliveries=0;
    int clock=0, confirmation=0, last_change=0;
    bool protected_task[16]{};
    while (clock < budget) {
        int early, published;
        if (policy == 0) {
            int bit = 1 << (clock % 16);
            int results = machine.response(n, early, published);
            early_actions += bool(early & bit);
            deliveries += bool(published & bit);
            ++clock;
            if (!(results & bit)) {
                int chosen = sequence.next(degree);
                putchar(chosen);
                edits[chosen].apply(machine);
                last_change = clock;
                ++proposals;
                ++accepted;
            } else {
                putchar(255);
            }
            if (clock == last_change + 16) { confirmation=clock; break; }
        } else {
            Machine previous = machine;
            int chosen = sequence.next(degree);
            edits[chosen].apply(machine);
            ++proposals;
            int results = machine.response(n, early, published);
            putchar(chosen);
            putchar(results % 256);
            putchar(results / 256);
            early_actions += __builtin_popcount(early);
            deliveries += __builtin_popcount(published);
            bool veto=false, prefix=true, updated[16];
            for (int i=0; i<16; ++i) {
                bool correct = results & (1 << i);
                if (protected_task[i] && !correct) veto = true;
                prefix = prefix && correct;
                updated[i] = policy == 1 ? correct : prefix;
            }
            if (veto) machine = previous;
            else {
                ++accepted;
                for (int i=0; i<16; ++i) protected_task[i] = updated[i];
            }
            clock += 16;
            if (prefix) { confirmation=clock; break; }
        }
    }
    for (int i=0; i<n; ++i) {
        putchar(machine.nodes[i].left);
        putchar(machine.nodes[i].right);
        putchar(machine.nodes[i].code);
    }
    for (int value : machine.selectors) putchar(value);
    printf("%08d %08d %08d %08d %08d %08d\n", clock, confirmation, proposals, accepted, early_actions, deliveries);
}

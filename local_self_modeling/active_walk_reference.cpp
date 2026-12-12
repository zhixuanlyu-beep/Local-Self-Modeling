// Independent interpreter. One byte represents eight (body, query) pairs.
// Evaluate goal zero and goal one separately after both query ticks.
#include "active_machine.hpp"

int main() {
    int n = getchar();
    if (n != 5 && n != 8) return 2;
    Edit edits[256];
    const int count = alternatives(n, edits);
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

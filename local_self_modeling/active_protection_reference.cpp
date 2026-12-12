// Per-task latches, separate goal evaluations and counterfactual decisions.
#include "active_machine.hpp"
#include "active_noise_reference.hpp"
#include <cstdlib>

int main(int argc, char** argv) {
    if (argc!=5) return 2;
    int n=atoi(argv[1]), policy=atoi(argv[2]), budget=atoi(argv[4]);
    if ((n!=5 && n!=8) || policy<0 || policy>7 || budget<1 || budget>262144) return 2;
    Sequence rng{strtoull(argv[3], nullptr, 10)};
    Sequence coin{rng.seed ^ 15111065706836454659ULL};
    Edit menu[256];
    int degree=alternatives(n, menu);
    Machine m{};
    int early_count=0, delivered=0, commits=0, overrides=0, mixed=0, to_high=0, to_low=0;
    bool previous[16]{}, protected_task[16]{};
    int step=0;
    while (step<budget) {
        ++step;
        int choice=rng.next(degree);
        Machine old=m;
        menu[choice].apply(m);
        int early, published, signal=0;
        int success=m.response(n, early, published, &signal);
        early_count += __builtin_popcount(early);
        delivered += __builtin_popcount(published);
        bool decline=false, all_decline=false, some=false, omitted=false;
        int net=0;
        for (int i=0; i<16; ++i) {
            bool good=(success >> i) & 1;
            if (policy==4) net += int(good)-int(previous[i]);
            if (!good && previous[i]) all_decline=true;
            if (!good && protected_task[i]) decline=true;
            if (protected_task[i]) some=true;
            else if (previous[i]) omitted=true;
        }
        bool keep;
        if (policy==4) keep=net>=0;
        else {
            bool free=(policy==2 || policy==3) && coin.next(4096)==0;
            mixed += some && omitted;
            if (free && decline) ++overrides;
            keep=free || !decline;
            if (keep && all_decline && !free) ++to_high;
            if (!keep) ++to_low;
        }
        int random_bits = policy==7 ? coin.next(256) : 0;
        if (keep) {
            ++commits;
            for (int i=0; i<16; ++i) {
                previous[i]=(success >> i)&1;
                bool enabled=policy==3 || ((policy==0 || policy==2) && (signal & (1<<i)));
                if (policy<5) protected_task[i]=enabled && previous[i];
                else if (previous[i]) {
                    bool hot=(signal >> i)&1;
                    if (policy==6) hot=!hot;
                    if (policy==7) hot=(random_bits >> (i/2))&1;
                    if (hot) protected_task[i]=true;
                }
            }
        } else m=old;
        putchar(choice);
        putchar(success%256); putchar(success/256);
        putchar((signal & success)%256); putchar((signal & success)/256);
        if (success==65535) break;
    }
    for (int i=0; i<n; ++i) {
        putchar(m.nodes[i].left); putchar(m.nodes[i].right); putchar(m.nodes[i].code);
    }
    for (int value : m.selectors) putchar(value);
    printf("%08d %08d %08d %08d %08d %08d %08d %08d\n",
           step, early_count, delivered, commits, overrides, mixed, to_high, to_low);
}

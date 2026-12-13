// Continue proposing even after a perfect incumbent. The monitor observes
// retained results separately from the outcomes of rejected trials.
#include "active_program.hpp"
#include "active_noise.hpp"
#include <cstdio>
#include <cstdlib>

void emit(int value) {
    putchar(value & 255);
    putchar(value >> 8);
}

template<int N> int run(Noise noise, bool veto) {
    Program<N> current;
    if (fread(current.code.data(),1,current.code.size(),stdin)!=current.code.size()) return 2;
    int probes=0, missed=0, signal=0;
    Word retained=current.receipts(probes,missed,&signal);
    if (retained!=65535) return 3;
    Word protected_tasks=veto ? retained : signal;
    int perfect=0, losses=0;
    for (int move=0; move<2*N*N+14*N-4; ++move) {
        auto next=current;
        next.edit(move);
        Word trial=next.receipts(probes,missed);
        if (trial==65535) ++perfect;
        else if (!(protected_tasks & ~trial)) ++losses;
    }
    emit(perfect); emit(losses);
    int commits=0;
    for (int step=0; step<4096; ++step) {
        int move=noise.edit<N>();
        auto candidate=current;
        candidate.edit(move);
        signal=0;
        Word result=candidate.receipts(probes,missed,&signal);
        Word selected=result & signal;
        if (!(protected_tasks & ~result)) {
            current=candidate;
            retained=result;
            protected_tasks=veto ? result : selected;
            ++commits;
        }
        putchar(move); emit(result); emit(selected); emit(retained);
    }
    emit(commits);
    for (auto value:current.code) putchar(value);
    return 0;
}

int main(int argc, char** argv) {
    if (argc!=4) return 2;
    Noise noise{0xd1b54a32d192ed03ULL ^ strtoull(argv[2],nullptr,10)};
    bool veto=atoi(argv[3]);
    switch (atoi(argv[1])) {
        case 5: return run<5>(noise,veto);
        case 8: return run<8>(noise,veto);
        default: return 2;
    }
}

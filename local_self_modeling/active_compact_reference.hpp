#pragma once
#include <array>

struct RateAudit {
    std::array<int,4> totals{};

    static int interval(int policy, bool failure, int index) {
        if (policy==11) return index ? 0 : (failure ? 4096 : 1);
        if (policy==16) return index>12 ? 0 : index==0 ? 1 : 1<<(index-1);
        if (index>2) return 0;
        constexpr int delay[]={1,64,4096};
        if (failure) return policy<=13 ? delay[index] : 1;
        return policy==13 || policy==14 ? delay[index] : 1;
    }

    void apply(int policy, int& position, int delta, int sample) {
        int period=interval(policy,delta<0,delta<0 ? position-1 : position);
        if (!period) return;
        ++totals[delta>0 ? 0 : 1];
        if (sample%period==0) {
            position+=delta;
            ++totals[delta>0 ? 2 : 3];
        }
    }
};

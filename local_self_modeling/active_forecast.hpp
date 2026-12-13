#pragma once
#include "active_compact.hpp"

// Read the entire forecast before training. A contradiction takes precedence.
struct Forecast {
    Compact compact;
    int strength[4]{};
    std::array<int,37> counts{};

    int predict(int old, int trial, int policy, bool& keep, int draw, int permissions=-1) {
        int code=0;
        for (int j=0;j<4;++j) if (strength[j]) code |= 1<<j;
        ++counts[code];
        int z=1, forecast=0, visits[4]{};
        for (int t=0;t<16;++t) {
            int j=2*z+(old>>t&1);
            visits[j] |= 1<<t;
            z=strength[j]>0;
            forecast |= z<<t;
        }
        counts[34]+=forecast==old;
        counts[35]+=forecast==(old&~(old+1));
        int missed=forecast & ~trial;
        if (missed) {
            keep=false;
            ++counts[16+code];
            counts[33]+=!(old & ~trial);
            if (policy!=8 && policy!=9) {
                int first=missed & -missed;
                for (int j=0;j<4;++j)
                    if (visits[j]&first) {
                        if (permissions>=0) draw=!(permissions & (1<<j));
                        if (policy>=11) compact.step(policy,strength[j],true,draw);
                        else --strength[j];
                        if (!strength[j]) ++counts[36];
                    }
            }
        } else {
            counts[32]+=!!(old & ~trial);
            int cap=policy==6 ? 64 : (policy==7 || policy>=9) ? 4096 : 1;
            for (int j=0;j<4;++j)
                if (policy!=9 && visits[j] && !(visits[j]&~trial) && strength[j]<cap)
                {
                    if (policy>=11) compact.step(policy,strength[j],false,draw);
                    else ++strength[j];
                }
        }
        return forecast;
    }
};

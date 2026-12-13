#pragma once
#include "active_program.hpp"
#include "active_noise.hpp"
#include <cstdio>
#include <cstdlib>

using Circuit=Program<5>;
int mask(const Circuit& p) {
    int probes=0,timeouts=0;
    return p.receipts(probes,timeouts);
}
int update(int old,int value,int& model) {
    int seen=0,bad=0,state=1;
    for (int i=0;i<16;++i) {
        int j=2*state+((old>>i)&1);
        seen|=1<<j;
        state=(model>>j)&1;
        if (!(value&(1<<i))) {
            bad|=1<<j;
            if (state) return j;
        }
    }
    model |= seen&~bad;
    return -1;
}
bool closed(const Circuit& p,int model,int omit) {
    if (!(model&(1<<omit)) || mask(p)==65535) return false;
    int old=mask(p);
    for (int k=0;k<116;++k) {
        auto trial=p;
        trial.edit(k);
        if (update(old,mask(trial),model)!=omit) return false;
    }
    return true;
}

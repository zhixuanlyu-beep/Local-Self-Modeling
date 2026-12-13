#pragma once
#include "active_compact_reference.hpp"

struct Evaluator {
    RateAudit rate;
    std::array<int,4> levels{};
    int tally[37]{};

    int evaluate(int a, int b, int arm, bool& accept, int sample) {
        bool previous=true, prefix=true, loss=false, exact=true, leading=true;
        int error=-1, output=0, number=0;
        bool seen[4]{}, failure[4]{};
        for (int i=3;i>=0;--i) number=2*number+(levels[i]!=0);
        tally[number]++;
        for (int i=0;i<16;++i) {
            bool incumbent=a%2, candidate=b%2;
            a/=2;
            b/=2;
            int address=(previous ? 2 : 0)+incumbent;
            previous=levels[address]!=0;
            seen[address]=true;
            if (!candidate) {
                failure[address]=true;
                if (previous && error<0) error=address;
                if (incumbent) loss=true;
            }
            if (previous) output+=1<<i;
            prefix=prefix && incumbent;
            if (previous!=prefix) leading=false;
            if (previous!=incumbent) exact=false;
        }
        tally[34]+=exact;
        tally[35]+=leading;
        if (error<0) {
            constexpr int maximum[]={1,64,4096,1,4096,4096};
            tally[32]+=loss;
            for (int j=0;j<4;++j)
                if (arm!=9 && seen[j] && !failure[j]) {
                    if (arm>10) rate.apply(arm,levels[j],1,sample);
                    else levels[j]=std::min(levels[j]+1,maximum[arm-5]);
                }
        } else {
            accept=false;
            tally[16+number]++;
            tally[33]+=!loss;
            if (arm<8 || arm>=10) {
                if (arm>10) rate.apply(arm,levels[error],-1,sample);
                else levels[error]-=1;
                tally[36]+=!levels[error];
            }
        }
        return output;
    }
};

#pragma once
#include "active_machine.hpp"
#include "active_noise_reference.hpp"
#include <cstdlib>

int response(const Machine& m) {
    int a,b;
    return m.response(5,a,b);
}
struct Forecast {
    int positive=0, visits[4]{};
    Forecast(int before,int bits) {
        for (int i=0;i<16;++i) {
            int address=((i==0 || (positive&(1<<(i-1)))) ? 2 : 0)+before%2;
            before/=2;
            visits[address]|=1<<i;
            if (bits&(1<<address)) positive|=1<<i;
        }
    }
    int reject(int result) const {
        int diff=positive&~result;
        for (int a=0;a<4;++a) if (visits[a]&(diff&-diff)) return a+1;
        return 0;
    }
};

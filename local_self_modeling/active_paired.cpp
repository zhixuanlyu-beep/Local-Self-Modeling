// One proposal at most, after the first release in an incumbent pass.
#include "active_program.hpp"
#include "active_forecast.hpp"
#include "active_noise.hpp"
#include <cstdio>
#include <cstdlib>

void emit(int n, int bytes=1) {
    for (int i=0;i<bytes;++i) putchar((n>>(8*i))&255);
}

template<int N> void run(int arm, Noise rng, int pairs, int reset, int clamp, int scale) {
    constexpr uint64_t d = N*(2*N+10)+4*(N-1);
    const uint64_t k = d+(arm>=32 ? 16 : 8);
    int routes=arm==37 ? 228 : 0;
    constexpr int editable[]={15,3,5,2,0,0};
    Program<N> p;
    Forecast learner;
    int bound[4]={-1,-1,-1,-1};
    if (arm==9 || arm==10) learner.strength[1]=learner.strength[3]=4096;
    int code=0, h=0, history=0;
    for (int drift=0; drift<2; ++drift) {
        if (drift && (reset&1)) p=Program<N>{};
        if (drift) {
            if (reset&6) code &= 240;
            if (reset&10) code &= 15;
            if (reset&18) h=0;
            if (reset&34) history=0;
            if (reset&64) learner=Forecast{};
            if (scale) {
                const int levels[]={0,1,64,4096,1,64,4096};
                for (int j=0;j<4;++j) {
                    auto& v=learner.strength[j];
                    if (scale==7) { if (j%2==0) v=0; }
                    else if (scale>=4) v=j%2 ? levels[scale] : 0;
                    else if (v) v=levels[scale];
                }
            }
        }
        learner.counts.fill(0);
        learner.compact.changes.fill(0);
        int probes=0, timeouts=0, successes=0, proposals=0, veto=0, bypass=0, last=0;
        for (int i=1; i<=pairs; ++i) {
            uint64_t u;
            do { u=rng.draw(); } while (u < -k%k);
            int draw=rng.draw()&16383;
            // Arms 17..24 discard this word to align the proposal streams.
            bool permit=draw==0;
            Word a=p.receipts(probes,timeouts,nullptr,drift);
            int move=255;
            const int window=(1<<(2+(code>>4)))-1;
            for (int t=0;t<16;++t) {
                int reply=t<8;
                int same=!!((reply ? history : ~history)&window);
                history=((history<<1)|reply)&131071;
                if (move!=255) continue;
                for (int x : {int(a>>t&1),same}) {
                    h=code>>(2*h+x)&1;
                    if (h) code &= ~(1<<(3-x));
                    else {
                        move=u%k;
                        ++proposals;
                        last=i;
                        break;
                    }
                }
            }
            auto trial=p;
            bool blocked=false;
            if (move!=255 && move>=d+8) {
                int bit=move-d-8, row=bit/2, dest=(routes>>(2*row))&3;
                int condition=2*(bound[row]>=0)+(bound[dest]>=0);
                blocked=!(editable[arm-32]&(1<<condition));
                if (!blocked) routes^=1<<bit;
            } else if (move<d) trial.edit(move);
            else if (move!=255) code ^= 1<<(move-d);
            Word b=trial.receipts(probes,timeouts,nullptr,drift);
            // Reset forces the same first probe on each trial.
            history=((history&1)<<16)|0xff00;
            successes+=__builtin_popcount(a)+__builtin_popcount(b);
            bool keep=move!=255 && !blocked;
            int predicted=0, binding=255;
            if (arm>=5) {
                if (move<d) {
                    if (arm>=25) {
                        int permissions=0;
                        if (!(code&15)) for (int j=0;j<4;++j)
                            if (bound[j]==code/16) permissions|=1<<j;
                        predicted=learner.predict(a,b,11,keep,0,permissions);
                        if (!keep && !(code&15) && arm!=28) {
                            int t=__builtin_ctz(unsigned(predicted & ~b));
                            int previous=t ? ((predicted>>(t-1))&1) : 1;
                            int j=2*previous+((a>>t)&1);
                            int dest=arm==25 ? j : arm==26 ? draw%4 : (j+1)%4;
                            if (arm>=29) dest=arm==29 ? (code>>4)%4 : arm==30 ? code>>6 : 0;
                            if (arm>=32) dest=(routes>>(2*j))&3;
                            if (bound[dest]<0) {
                                bound[dest]=code/16;
                                binding=16*dest+bound[dest];
                            }
                        }
                    } else if (arm>=20) {
                        int permissions=code>>4;
                        if (arm==23) {
                            int missing=permissions^15;
                            permissions=(missing&(missing-1)) ? 0 : missing;
                        } else if (arm==24) {
                            permissions=permissions==14 ? 15 : 0;
                        } else if (arm==22) {
                            int reversed=0;
                            for (int j=0;j<4;++j) reversed|=((permissions>>j)&1)<<(3-j);
                            permissions=reversed;
                        }
                        if ((arm!=20 && (code&15)) || drift*pairs+i==clamp) permissions=0;
                        predicted=learner.predict(a,b,11,keep,0,permissions);
                    } else if (arm>=17) {
                        bool erode=(arm==17 && !(code&15)) || (arm==18 && code==240);
                        predicted=learner.predict(a,b,11,keep,erode ? 0 : 1);
                    } else predicted=learner.predict(a,b,arm,keep,draw);
                    veto+=!keep;
                }
            } else if (arm && (a & ~(a+1) & ~b)) {
                bool empty=(code&15)==0;
                if ((arm==2 && permit) || (arm==3 && empty) || (arm==4 && code==240))
                    ++bypass;
                else { keep=false; ++veto; }
            }
            if (arm<20 && drift*pairs+i==clamp) {
                if (move>=d) std::abort();
                keep=!keep;
            }
            if (keep) p=trial;
            emit(a,2); emit(b,2); emit(move); emit(keep); emit(code); emit(h);
            if (arm>=5) {
                for (int x:learner.strength) emit(x,2);
                emit(predicted,2);
                if (arm>=25) emit(binding);
                if (arm>=32) emit(routes);
            }
        }
        for (auto x:p.code) emit(x);
        for (int x:{successes,probes,timeouts,proposals,veto,bypass,last,code,h,history})
            emit(x,4);
        if (arm>=5) for (int x:learner.counts) emit(x,4);
        if (arm>=11) for (int x:learner.compact.changes) emit(x,4);
    }
}

int main(int argc,char** argv) {
    if (argc==2 && atoi(argv[1])==11) {
        for (int arm=11;arm<=16;++arm)
            for (bool down:{false,true})
                for (int i=0;i<Compact::limit(arm);++i)
                    for (int x=0;x<4096;++x)
                        putchar(Compact::allowed(arm,i,down,x));
        return 0;
    }
    if (argc<5 || argc>8) return 2;
    int scale=argc==8 ? atoi(argv[7]) : 0;
    if (scale<0 || scale>7) return 2;
    int clamp=argc>=7 ? atoi(argv[6]) : 0;
    int reset=argc>=6 ? atoi(argv[5]) : 0;
    if (reset<0 || reset>127) return 2;
    int n=atoi(argv[1]), arm=atoi(argv[2]), pairs=atoi(argv[4]);
    Noise rng{strtoull(argv[3],nullptr,10)};
    if (arm<0 || arm>37 || pairs<1 || pairs>131072) return 2;
    if (n==5) run<5>(arm,rng,pairs,reset,clamp,scale);
    else if (n==8) run<8>(arm,rng,pairs,reset,clamp,scale);
    else return 2;
}

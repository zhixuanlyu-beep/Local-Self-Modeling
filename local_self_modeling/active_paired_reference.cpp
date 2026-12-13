// Split target response, explicit prefix walk and distances to last replies.
#include "active_machine.hpp"
#include "active_forecast_reference.hpp"
#include "active_noise_reference.hpp"
#include <cstdlib>

int main(int argc,char** argv) {
    if (argc==2 && atoi(argv[1])==11) {
        for (int p=11;p<17;++p)
            for (int direction:{1,-1})
                for (int j=0;RateAudit::interval(p,direction<0,j);++j)
                    for (int x=0;x<4096;++x) {
                        int v=j+(direction<0);
                        int old=v;
                        RateAudit test;
                        test.apply(p,v,direction,x);
                        putchar(v!=old);
                    }
        return 0;
    }
    if (argc<5 || argc>8) return 2;
    int remap=argc==8 ? atoi(argv[7]) : 0;
    if (remap<0 || remap>7) return 2;
    int intervention=argc>=7 ? atoi(argv[6]) : 0;
    int wipe=argc>=6 ? atoi(argv[5]) : 0;
    if (wipe<0 || wipe>127) return 2;
    int n=atoi(argv[1]), policy=atoi(argv[2]), rounds=atoi(argv[4]);
    if ((n!=5 && n!=8) || policy<0 || policy>37 || rounds<1 || rounds>131072) return 2;
    Sequence stream{strtoull(argv[3],nullptr,10)};
    Edit options[256];
    int d=alternatives(n,options);
    Machine system{};
    Evaluator evaluator;
    int registered[4]{};
    int route[4]{};
    if (policy==37) for (int i=0;i<4;++i) route[i]=i;
    if (policy==9 || policy==10) evaluator.levels={0,4096,0,4096};
    bool bits[8]{};
    int latch=0, age[2]={1,18};
    auto number=[&]() {
        int value=0;
        for (int j=7;j>=0;--j) value=value*2+bits[j];
        return value;
    };
    for (int inv : {0,1}) {
        if (inv && wipe%2) system=Machine{};
        if (inv) {
            if (wipe>=64) evaluator.levels.fill(0);
            auto& weights=evaluator.levels;
            if (remap==7) weights[0]=weights[2]=0;
            else if (remap) {
                int magnitude=1<<(6*((remap-1)%3));
                if (remap>3) weights={0,magnitude,0,magnitude};
                else for (int& x:weights) if (x!=0) x=magnitude;
            }
            int fields=(wipe/2)%2 ? 15 : wipe/4;
            for (int i=0;i<8;++i)
                if (fields>>(i/4)&1) bits[i]=false;
            if (fields&4) latch=0;
            if (fields&8) { age[0]=1; age[1]=18; }
        }
        for (auto& x:evaluator.tally) x=0;
        evaluator.rate.totals.fill(0);
        int delivered=0, early=0, total=0, edits=0, rejected=0, overrides=0, quiet=0;
        auto execute=[&]() {
            int short_path,valid;
            int ok=system.response(n,short_path,valid);
            early+=__builtin_popcount(short_path);
            delivered+=__builtin_popcount(valid);
            if (inv) ok=valid^ok;
            total+=__builtin_popcount(ok);
            return ok;
        };
        for (int r=0;r<rounds;++r) {
            int choice=stream.next(d+(policy>=32 ? 16 : 8));
            int sample=stream.next(16384);
            bool exempt=!sample;
            int before=execute();
            bool request=false;
            for (int trial=0;trial<32;++trial) {
                int receipt=(trial%16)/8==0;
                int match=age[receipt]<=2+number()/16;
                age[receipt]=1;
                ++age[1-receipt];
                if (trial>=16 || request) continue;
                for (int symbol : {int(bool(before & (1<<trial))), match}) {
                    latch=bits[latch*2+symbol];
                    if (!latch) { request=true; break; }
                    bits[symbol ? 2 : 3]=false;
                }
            }
            Machine saved=system;
            bool allowed_edit=true;
            if (request) {
                ++edits;
                quiet=0;
                if (choice<d) options[choice].apply(system);
                else if (choice<d+8) bits[choice-d]=!bits[choice-d];
                else {
                    int row=(choice-d-8)/2;
                    bool empty=!registered[row], occupied=registered[route[row]]!=0;
                    allowed_edit=policy==32 || (policy==33 && empty) ||
                                 (policy==34 && !occupied) || (policy==35 && empty && occupied);
                    if (allowed_edit) route[row]^=1<<((choice-d-8)%2);
                }
            } else ++quiet;
            int after=execute();
            Machine proposed=system;
            bool lost=false;
            for (int t=0;t<16 && (before>>t&1);++t)
                if (!(after>>t&1)) lost=true;
            bool keep=request && allowed_edit;
            int prediction=0, write=255;
            if (policy>=5) {
                if (request && choice<d) {
                    if (policy>=20) {
                        bool allowed=policy==20 || number()%16==0;
                        int state=1;
                        for (int t=0;t<16;++t) {
                            int address=2*state+((before>>t)&1);
                            state=evaluator.levels[address];
                            if (state && !(after>>t&1)) {
                                if (policy>=25) {
                                    int w=number()/16;
                                    bool empty=allowed;
                                    allowed=empty && registered[address]==(1<<w);
                                    int slot=address;
                                    if (policy==26) slot=sample&3;
                                    if (policy==27) slot=address==3 ? 0 : address+1;
                                    if (policy==29) slot=bits[4]+2*bits[5];
                                    if (policy==30) slot=bits[6]+2*bits[7];
                                    if (policy==31) slot=0;
                                    if (policy>=32) slot=route[address];
                                    if (empty && policy!=28 && !registered[slot]) {
                                        registered[slot]=1<<w;
                                        write=(slot<<4)|w;
                                    }
                                    break;
                                }
                                if (policy>=23) {
                                    int zero=policy==23 ? address : 0;
                                    for (int j=0;j<4;++j) allowed &= bits[j+4] == (j!=zero);
                                } else allowed &= bits[policy==22 ? 7-address : 4+address];
                                break;
                            }
                        }
                        if (intervention==1+inv*rounds+r) allowed=false;
                        prediction=evaluator.evaluate(before,after,11,keep,!allowed);
                    } else if (policy>=17) {
                        bool permit=policy!=19;
                        for (int j=0;j<4;++j) {
                            if (bits[j]) permit=false;
                            if (policy==18 && !bits[j+4]) permit=false;
                        }
                        prediction=evaluator.evaluate(before,after,11,keep,!permit);
                    } else prediction=evaluator.evaluate(before,after,policy,keep,sample);
                    if (!keep) { ++rejected; system=saved; }
                }
            } else if (policy && lost) {
                bool release=exempt && policy==2;
                if (policy>=3) {
                    release=true;
                    for (int j=0;j<4;++j) {
                        if (bits[j]) release=false;
                        if (policy==4 && !bits[j+4]) release=false;
                    }
                }
                if (release) ++overrides;
                else {
                    ++rejected;
                    system=saved;
                    keep=false;
                }
            }
            if (policy<20 && intervention==1+inv*rounds+r) {
                if (!request || choice>=d) return 3;
                system=keep ? saved : proposed;
                keep=!keep;
            }
            for (int x:{before%256,before/256,after%256,after/256,
                        request ? choice : 255,int(keep),number(),latch}) putchar(x);
            if (policy>=5) {
                for (int level:evaluator.levels) { putchar(level%256); putchar(level/256); }
                putchar(prediction%256); putchar(prediction/256);
                if (policy>=25) putchar(write);
                if (policy>=32) putchar(route[0]+4*route[1]+16*route[2]+64*route[3]);
            }
        }
        for (int i=0;i<n;++i) {
            putchar(system.nodes[i].left);
            putchar(system.nodes[i].right);
            putchar(system.nodes[i].code);
        }
        for (auto x:system.selectors) putchar(x);
        printf("%d %d %d %d %d %d %d %d %d\n",total,early,delivered,edits,rejected,
               overrides,quiet,number(),latch);
        if (policy>=5) {
            for (int v:evaluator.tally) printf("%d ",v);
            for (int v:evaluator.levels) printf("%d ",v);
            if (policy>=11) for (int v:evaluator.rate.totals) printf("%d ",v);
            putchar(10);
        }
    }
}

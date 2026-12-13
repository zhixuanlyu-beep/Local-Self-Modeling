// Rebuild the state from paired events, including the draw used only by blind routing.
#include "active_noise_reference.hpp"
#include <cstdio>
#include <cstdlib>
#include <array>
struct Map {
    int time[4]{}, value[4]{};
    int bind(int slot,int w,int t) {
        if (time[slot]) return 255;
        time[slot]=t;
        value[slot]=w;
        return slot*16+w;
    }
    void dump() const {
        for (int j=0;j<4;++j) printf("%d %d ",time[j],time[j] ? value[j] : -1);
    }
};
int main(int argc,char** argv) {
    if (argc!=5) return 2;
    int n=atoi(argv[1]), arm=atoi(argv[2]), limit=atoi(argv[4]);
    Sequence rng{strtoull(argv[3],nullptr,10)};
    int d=2*n*n+14*n-4, model=0;
    Map maps[4];
    const bool mutable_route=arm>=32;
    int route=arm==37 ? 228 : 0;
    const int index=arm>=29 ? 0 : arm-25;
    int gate_state=0,h=0,history=0;
    for (int epoch=0;epoch<2;++epoch) {
        int eligible[4]{},clears[4]{};
        int attempts=0,changes=0,first=0,identity=0;

        for (int k=1;k<=limit;++k) {
            unsigned char data[20];
            if (fread(data,mutable_route ? 20 : 19,1,stdin)!=1) return 3;
            auto word=[&](int pos){ return data[pos]+256*data[pos+1]; };
            int old=word(0),next=word(2),move=data[4],gate=data[6],w=gate>>4;
            int ordinal=rng.next(d+(mutable_route ? 16 : 8)),blind=rng.next(16384)%4;
            if (move!=255 && move!=ordinal) return 4;
            bool blocked=false;
            if (mutable_route) {
                bool request=false;
                for (int t=0;t<32;++t) {
                    int bit=t%16<8;
                    int mask=(1<<(2+gate_state/16))-1;
                    bool matched=(mask&(bit ? history : ~history))!=0;
                    history=((history<<1)|bit)&131071;
                    if (request || t>=16) continue;
                    for (int x:{(old>>t)&1,int(matched)}) {
                        h=(gate_state>>(2*h+x))&1;
                        if (!h) { request=true; break; }
                        gate_state&=~(1<<(3-x));
                    }
                }
                if (request!=(move!=255) || data[7]!=h) return 8;
                if (request && move>=d && move<d+8) gate_state^=1<<(move-d);
                if (gate_state!=gate) return 9;
                if (request && move>=d+8) {
                    int bit=move-d-8,row=bit/2,target=(route>>(2*row))&3;
                    ++attempts;
                    bool x=maps[0].time[row],y=maps[0].time[target];
                    switch (arm) {
                        case 32: break;
                        case 33: blocked=x; break;
                        case 34: blocked=y; break;
                        case 35: blocked=x || !y; break;
                        default: blocked=true;
                    }
                    if (!blocked) { route^=1<<bit; ++changes; }
                }
                if (data[19]!=route) return 10;
                if (route==228) {
                    ++identity;
                    if (!first) first=k;
                }
            }
            int predicted=0,veto=-1,binding=255,seen=0,bad=0;
            if (move<d) {
                for (int t=0;t<16;++t) {
                    int prev=!t || (predicted&(1<<(t-1)));
                    int j=prev*2+((old>>t)&1);
                    seen|=1<<j;
                    if (model&(1<<j)) predicted|=1<<t;
                    if (!(next&(1<<t))) {
                        bad|=1<<j;
                        if (veto<0 && (predicted&(1<<t))) veto=j;
                    }
                }
                if (veto<0) model|=seen&~bad;
                else if (gate%16==0) {
                    ++eligible[veto];
                    auto& live=maps[index];
                    if (live.time[veto] && live.value[veto]==w) {
                        model^=1<<veto;
                        ++clears[veto];
                    }
                    int slots[]={veto,blind,(veto+1)%4};
                    if (mutable_route) {
                        binding=live.bind((route>>(2*veto))&3,w,epoch*limit+k);
                    } else if (arm>=29) {
                        int slot=arm==29 ? w&3 : arm==30 ? w/4 : 0;
                        binding=live.bind(slot,w,epoch*limit+k);
                    } else for (int a=0;a<3;++a) {
                        int event=maps[a].bind(slots[a],w,epoch*limit+k);
                        if (arm==25+a) binding=event;
                    }
                }
            } else if (next!=old) return 5;
            if (word(16)!=predicted || data[5]!=(veto<0 && move!=255 && !blocked) || data[18]!=binding) return 6;
            for (int j=0;j<4;++j) if (word(8+2*j)!=((model>>j)&1)) return 7;
        }
        for (int x:eligible) printf("%d ",x);
        for (int x:clears) printf("%d ",x);
        for (auto& map:maps) map.dump();
        if (mutable_route) printf("%d %d %d %d %d",attempts,changes,first,identity,route);
        putchar(10);
    }
    return getchar()!=EOF;
}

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
    const int index=arm>=29 ? 0 : arm-25;
    for (int epoch=0;epoch<2;++epoch) {
        int eligible[4]{},clears[4]{};
        for (int k=1;k<=limit;++k) {
            unsigned char data[19];
            if (fread(data,1,19,stdin)!=19) return 3;
            auto word=[&](int pos){ return data[pos]+256*data[pos+1]; };
            int old=word(0),next=word(2),move=data[4],gate=data[6],w=gate>>4;
            int ordinal=rng.next(d+8),blind=rng.next(16384)%4;
            if (move!=255 && move!=ordinal) return 4;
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
                    if (arm>=29) {
                        int slot=arm==29 ? w&3 : arm==30 ? w/4 : 0;
                        binding=live.bind(slot,w,epoch*limit+k);
                    } else for (int a=0;a<3;++a) {
                        int event=maps[a].bind(slots[a],w,epoch*limit+k);
                        if (arm==25+a) binding=event;
                    }
                }
            } else if (next!=old) return 5;
            if (word(16)!=predicted || data[5]!=(veto<0 && move!=255) || data[18]!=binding) return 6;
            for (int j=0;j<4;++j) if (word(8+2*j)!=((model>>j)&1)) return 7;
        }
        for (int x:eligible) printf("%d ",x);
        for (int x:clears) printf("%d ",x);
        for (auto& map:maps) map.dump();
        putchar(10);
    }
    return getchar()!=EOF;
}

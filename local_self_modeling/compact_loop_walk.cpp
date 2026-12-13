// One bit per seed. Only the fixed input schedule and trace format are specific
// to the experiment. All task, gate, prediction and feedback logic comes from stdin.
#include "active_noise.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <iostream>
#include <vector>

struct Mux { unsigned s, a, b; };
using Word = uint64_t;
int main() {
    unsigned count, first, lanes, rounds;
    if (!(std::cin >> count >> first >> lanes >> rounds) ||
        !lanes || lanes>64 || !rounds || rounds>131072 || count>100000) return 2;
    std::vector<Mux> gates(count);
    constexpr unsigned state=102, inputs=state+8+124+12+1+8;
    const unsigned base=count+2;
    std::vector<Word> w(base+inputs);
    w[1]=~Word(0);
    unsigned index=2;
    for (auto& g:gates) {
        if (!(std::cin >> g.s >> g.a >> g.b)) return 2;
        for (auto k:{g.s,g.a,g.b})
            if ((k>=index && k<base) || k>=w.size()) return 2;
        ++index;
    }
    std::array<unsigned,52+state> endpoints;
    for (auto& x:endpoints) if (!(std::cin >> x) || x>=w.size()) return 2;
    std::vector<Noise> rng(lanes);
    std::vector<std::vector<unsigned char>> traces(lanes);
    for (unsigned j=0;j<lanes;++j) {
        rng[j].state=first+j;
        traces[j].reserve(2*(18*rounds+state));
    }
    Word *body=w.data()+base+state, *moves=body+8, *noise=moves+124;
    for (int k:{3,4,6,7}) body[k]=w[1];
    for (int k=0;k<4;++k) noise[14+2*k]=w[1];
    std::array<unsigned,64> choice;
    for (int epoch=0;epoch<2;++epoch) {
        noise[12]=w[epoch];
        for (unsigned t=0;t<rounds;++t) {
            std::fill(moves,noise+12,0);
            for (unsigned j=0;j<lanes;++j) {
                constexpr Word degree=124;
                Word x;
                do { x=rng[j].draw(); } while (x < -degree%degree);
                choice[j]=x%degree;
                moves[choice[j]] |= Word(1)<<j;
                x=rng[j].draw();
                for (int k=0;k<12;++k) noise[k] |= ((x>>k)&1)<<j;
            }
            index=2;
            for (auto g:gates)
                w[index++]=w[g.a] ^ (w[g.s] & (w[g.a]^w[g.b]));
            std::array<Word,52+state> out;
            for (unsigned i=0;i<out.size();++i) out[i]=w[endpoints[i]];
            for (unsigned j=0;j<lanes;++j) {
                auto read=[&](int pos,int n) {
                    unsigned v=0;
                    for (int k=0;k<n;++k) v|=((out[pos+k]>>j)&1)<<k;
                    return v;
                };
                auto& data=traces[j];
                auto word=[&](unsigned v){ data.push_back(v&255); data.push_back(v>>8); };
                word(read(0,16));
                word(read(16,16));
                bool request=read(32,1), enabled=read(33,1), veto=read(34,1), keep=read(35,1);
                if (enabled!=(request && choice[j]<116) || (veto && !enabled)
                    || keep!=(request && !veto)) return 3;
                data.push_back(request ? choice[j] : 255);
                data.push_back(keep);
                data.push_back(read(52+72,8));
                data.push_back(read(52+80,1));
                for (int k=0;k<4;++k) word(read(52+98+k,1));
                word(read(36,16));
                if (t+1==rounds)
                    for (unsigned k=0;k<state;++k) data.push_back(read(52+k,1));
            }
            std::copy(out.begin()+52,out.end(),w.begin()+base);
        }
    }
    for (auto& trace:traces)
        if (std::fwrite(trace.data(),1,trace.size(),stdout)!=trace.size()) return 4;
}

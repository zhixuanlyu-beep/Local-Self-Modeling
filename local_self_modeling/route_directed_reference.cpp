// Same offline optimization schedule, alternate RNG, task and forecast engines.
#include "erosion_low_reference.hpp"
#include "active_noise_reference.hpp"
struct Noise {
    Sequence seq;
    explicit Noise(uint64_t seed):seq{seed} {}
    uint64_t draw() {
        uint64_t x=seq.seed+(++seq.ordinal)*11400714819323198485ULL;
        x=(x^(x>>30))*13787848793156543929ULL;
        x=(x^(x>>27))*10723151780598845931ULL;
        return x^(x>>31);
    }
    template<int N> int edit() { return seq.next(116); }
};
struct Circuit {
    std::array<Byte,19> code{};
    Machine decode() const {
        Machine m{};
        for (int k=0;k<5;++k) m.nodes[k]={code[3*k],code[3*k+1],code[3*k+2]};
        for (int j=0;j<4;++j) m.selectors[j]=code[15+j];
        return m;
    }
    void edit(int ordinal) {
        static Edit options[116];
        static const int n=alternatives(5,options);
        if (ordinal<0 || ordinal>=n) std::abort();
        auto m=decode();
        options[ordinal].apply(m);
        for (int k=0;k<5;++k) {
            code[3*k]=m.nodes[k].left;
            code[3*k+1]=m.nodes[k].right;
            code[3*k+2]=m.nodes[k].code;
        }
        for (int j=0;j<4;++j) code[15+j]=m.selectors[j];
    }
};
int mask(const Circuit& p) { return response(p.decode()); }
bool silent(const Circuit& p) {
    int early,valid;
    p.decode().response(5,early,valid);
    return valid==0;
}
int update(int old,int value,int& bits) {
    Forecast f(old,bits);
    if (int j=f.reject(value)) return j-1;
    for (int a=0;a<4;++a)
        if (f.visits[a] && (f.visits[a]&value)==f.visits[a]) bits|=1<<a;
    return -1;
}
bool closed(const Circuit& p,int bits,int address) {
    Forecast f(mask(p),bits);
    if (mask(p)==65535) return false;
    for (int k=115;k>=0;--k) {
        Circuit q=p;
        q.edit(k);
        if (f.reject(mask(q))!=address+1) return false;
    }
    return true;
}
#include "route_directed_search.hpp"

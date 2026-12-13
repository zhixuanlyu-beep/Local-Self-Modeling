#include "erosion_low_reference.hpp"

int main(int argc,char** argv) {
    if (argc!=5 && argc!=6) return 2;
    int address=atoi(argv[1]),policy=atoi(argv[2]),limit=atoi(argv[4]);
    Sequence rng{strtoull(argv[3],nullptr,10)};
    Machine system{};
    Edit edits[116];
    int size=alternatives(5,edits),bits=0;
    bool stop=false;
    for (int i=0;i<limit && !stop;++i) {
        int index=rng.next(size);
        Machine next=system;
        edits[index].apply(next);
        int success=response(next);
        Forecast f(response(system),bits);
        int failure=f.reject(success);
        if (failure) {
            if (policy && failure!=address+1) bits&=~(1<<(failure-1));
        } else {
            system=next;
            for (int a=0;a<4;++a)
                if (f.visits[a] && !(f.visits[a]&~success)) bits|=1<<a;
        }
        for (int x:{index,success%256,success/256,failure,bits}) putchar(x);
        if (argc==6) {
            if ((i+1)%1024==0) {
                for (int k=0;k<5;++k) {
                    auto c=system.nodes[k];
                    for (int x:{c.left,c.right,c.code}) putchar(x);
                }
                for (auto x:system.selectors) putchar(x);
            }
            continue;
        }
        int before=response(system);
        Forecast g(before,bits);
        if (before==65535 || !g.visits[address] || !(bits&(1<<address))) continue;
        stop=true;
        for (int k=size-1;k>=0;--k) {
            auto neighbor=system;
            edits[k].apply(neighbor);
            if (g.reject(response(neighbor))!=address+1) { stop=false; break; }
        }
    }
    for (int i=0;i<5;++i) {
        auto c=system.nodes[i];
        for (int x:{c.left,c.right,c.code}) putchar(x);
    }
    for (int x:system.selectors) putchar(x);
    putchar(stop);
}

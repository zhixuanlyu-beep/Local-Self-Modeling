#include "erosion_low.hpp"
#include <array>

bool require_accept=false;
int path[3],hits[3],example[3][3];
void expand(Circuit p,int model,int omit,int depth) {
    int old=mask(p);
    for (int k=0;k<116;++k) {
        path[depth]=k;
        auto next=p;
        next.edit(k);
        int bits=model;
        int j=update(old,mask(next),bits);
        if (j>=0) {
            if (require_accept) continue;
            next=p;
            if (j!=omit) bits^=1<<j;
        }
        if (closed(next,bits,omit) && !hits[depth]++)
            for (int i=0;i<=depth;++i) example[depth][i]=path[i];
        if (depth<2) expand(next,bits,omit,depth+1);
    }
}
int main(int argc,char** argv) {
    if (argc!=2 && argc!=3) return 2;
    require_accept=argc==3;
    Circuit p;
    for (auto& c:p.code) c=getchar();
    expand(p,5,atoi(argv[1]),0);
    for (int k=0;k<3;++k) {
        printf("%d",hits[k]);
        if (hits[k]) for (int i=0;i<=k;++i) printf(" %d",example[k][i]);
        puts("");
    }
}

#include "erosion_low.hpp"

int main(int argc,char** argv) {
    if (argc!=5 && argc!=6) return 2;
    int omit=atoi(argv[1]),clear=atoi(argv[2]),cap=atoi(argv[4]);
    Noise random{strtoull(argv[3],nullptr,10)};
    Circuit p;
    int model=0,old=0;
    bool trapped=false;
    for (int i=0;i<cap && !trapped;++i) {
        auto trial=p;
        int move=random.edit<5>();
        trial.edit(move);
        int value=mask(trial),j=update(old,value,model);
        if (j<0) { p=trial; old=value; }
        else if (clear && j!=omit) model^=1<<j;
        for (int x:{move,value&255,value>>8,j+1,model}) putchar(x);
        if (argc==6) {
            if ((i+1)%1024==0) for (auto x:p.code) putchar(x);
            continue;
        }
        if (j<0 || (clear && j!=omit)) trapped=closed(p,model,omit);
    }
    for (auto x:p.code) putchar(x);
    putchar(trapped);
}

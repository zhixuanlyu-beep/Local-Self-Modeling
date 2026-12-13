// Decode the external paired trace. No dependence on either simulator.
#include <cstdio>
#include <cstdlib>
int main(int argc,char** argv) {
    if (argc!=5) return 2;
    int n=atoi(argv[1]), rule=atoi(argv[2]), limit=atoi(argv[3]), suppress=atoi(argv[4]);
    int edits=2*n*n+14*n-4, table=0, first=0, address=-1;
    for (int epoch=0;epoch<2;++epoch) {
        int counts[2][4]{};
        for (int t=1;t<=limit;++t) {
            unsigned char data[18];
            if (fread(data,1,18,stdin)!=18) return 3;
            auto word=[&](int i){return data[i]+256*data[i+1];};
            int old=word(0), trial=word(2), move=data[4], gate=data[6];
            int forecast=0, conflict=-1, seen=0, failed=0;
            if (move<edits) {
                for (int k=0;k<16;++k) {
                    int previous=k==0 ? 1 : (forecast>>(k-1))&1;
                    int j=2*previous+((old>>k)&1);
                    seen|=1<<j;
                    forecast|=((table>>j)&1)<<k;
                    if (!(trial&(1<<k))) {
                        failed|=1<<j;
                        if (conflict<0 && (forecast&(1<<k))) conflict=j;
                    }
                }
                if (conflict<0) table |= seen & ~failed;
                else {
                    int pos=rule==22 ? 3-conflict : conflict;
                    bool allow=(rule==20 || !(gate&15)) && (gate&(16<<pos));
                    if (rule==23) allow=gate==16*(15-(1<<conflict));
                    if (rule==24) allow=gate==224;
                    ++counts[allow][conflict];
                    int pair=epoch*limit+t;
                    if (allow && !first) { first=pair; address=conflict; }
                    if (allow && pair!=suppress) table &= ~(1<<conflict);
                }
            } else if (old!=trial || (move!=255 && move>=edits+8)) return 4;
            if (word(16)!=forecast || data[5]!=(move!=255 && conflict<0)) return 5;
            for (int j=0;j<4;++j) if (word(8+2*j)!=((table>>j)&1)) return 6;
        }
        for (auto& row:counts) for (int x:row) printf("%d ",x);
    }
    printf("%d %d\n",first,address);
    return getchar()!=EOF || (suppress && suppress!=first);
}

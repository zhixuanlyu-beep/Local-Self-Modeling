// Offline discovery. All positive paths are checked by independent task replay.
#include <algorithm>
#include <vector>
using Path=std::vector<int>;
bool extended;
Circuit record;

Circuit random_program(Noise& rng) {
    Circuit p;
    for (int i=0;i<19;++i) p.code[i]=rng.draw()%(i>=15?5:i%3==2?16:9);
    return p;
}
Path assemble(Circuit p) {
    int release=p.code[17];
    for (int bit=0;bit<4;++bit) {
        if (!(p.code[3*release+2]&(1<<bit))) continue;
        Circuit before=p;
        before.edit(20*release+16+bit);
        if (!silent(before)) continue;
        Path path;
        if (release) path.push_back(107+release);
        for (int i=0;i<5;++i)
            for (int k=0;k<2;++k)
                if (p.code[3*i+k]) path.push_back(20*i+8*k+p.code[3*i+k]-1);
        for (int k:{0,1,3}) if (p.code[15+k]) path.push_back(100+4*k+p.code[15+k]-1);
        for (int pass=0;pass<2;++pass) for (int i=0;i<5;++i)
            if ((i==release)==bool(pass))
                for (int k=0;k<4;++k)
                    if (before.code[3*i+2]&(1<<k)) path.push_back(20*i+16+k);
        path.push_back(20*release+16+bit);
        return path;
    }
    return {};
}
int rank3(const Circuit& p) {
    int old=mask(p);
    if (!(old&1) || old==65535) return -1;
    int rank=0;
    for (int i=0;i<116;++i) {
        Circuit q=p; q.edit(i);
        int failed=(~mask(q))&65535;
        rank+=bool(old&(failed&-failed));
    }
    return rank;
}
Path reach3(const Circuit& p) {
    for (int i=0;i<116;++i) {
        Circuit prev=p; prev.edit(i);
        int t=0,old=mask(prev);
        update(0,old,t);
        if (update(old,mask(p),t)>=0 || !closed(p,t,3)) continue;
        auto result=assemble(prev);
        if (result.empty()) continue;
        for (int k=0;k<116;++k) {
            Circuit next=prev; next.edit(k);
            if (next.code==p.code) { result.push_back(k); return result; }
        }
    }
    return {};
}
void report(int it,int best,int count,const Path& path) {
    printf("%d %d %d",it,best,count);
    if (extended) for (int x:record.code) printf(" %d",x);
    for (int k:path) printf(" %d",k);
    puts("");
}
void high(Noise rng) {
    int best=-1,rank=-1,count=0;
    Circuit p;
    for (int it=0;it<(extended ? 131072 : 32768);++it) {
        if (!(it%(extended ? 32768 : 2048))) { p=random_program(rng); rank=rank3(p); }
        Circuit q=p; q.edit(rng.edit<5>());
        if (extended && !(rng.draw()%4)) q.edit(rng.edit<5>());
        int r=rank3(q);
        if (r>best) record=q;
        best=std::max(best,r);
        if (r==116) {
            ++count;
            Path path=reach3(q);
            if (!path.empty()) return report(it+1,best,count,path);
        }
        if (r>=rank || (r+1==rank && !(rng.draw()%16))) { p=q; rank=r; }
    }
    report(extended ? 131072 : 32768,best,count,{});
}
void low(Noise rng) {
    int count=0,best=0;
    for (int it=0;it<(extended ? 262144 : 65536);++it) {
        Circuit p=random_program(rng);
        int a=mask(p);
        if (a&1 || !a) continue;
        Path prefix=assemble(p);
        if (prefix.empty()) continue;
        for (int i=0;i<116;++i) {
            Circuit q=p; q.edit(i);
            int b=mask(q),t=0;
            if ((b&1) || update(a,b,t)>=0 || t!=1) continue;
            ++count;
            Circuit current=q;
            Path path=prefix;
            path.push_back(i);
            for (int k=0;k<(extended ? 2048 : 256);++k) {
                int move=k<116 ? k : rng.edit<5>();
                if (k==116) { current=q; t=1; path.resize(prefix.size()+1); }
                Circuit next=current; next.edit(move);
                int table=t,old=mask(next);
                if (update(mask(current),old,table)>=0 || old==65535) continue;
                int rank=0;
                for (int j=0;j<116;++j) {
                    Circuit child=next; child.edit(j);
                    int trial=table;
                    if (update(old,mask(child),trial)!=0) break;
                    ++rank;
                }
                if (rank>best) record=next;
                best=std::max(best,rank);
                if (rank==116) { path.push_back(move); return report(it+1,best,count,path); }
                if (k>=116) { current=next; t=table; path.push_back(move); }
            }
        }
    }
    report(extended ? 262144 : 65536,best,count,{});
}
int main(int argc,char** argv) {
    if (argc!=3 && argc!=4) return 2;
    extended=argc==4;
    Noise rng{strtoull(argv[2],nullptr,10)};
    if (atoi(argv[1])==0) low(rng);
    else high(rng);
}

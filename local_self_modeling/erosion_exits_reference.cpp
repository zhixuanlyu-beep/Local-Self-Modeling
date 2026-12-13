#include "erosion_low_reference.hpp"
#include <vector>

struct Node {
    Machine m;
    int bits;
    std::vector<int> path;
};
int main(int argc,char** argv) {
    if (argc!=2 && argc!=3) return 2;
    int omit=atoi(argv[1])+1;
    Machine start{};
    for (int i=0;i<5;++i) start.nodes[i]={getchar(),getchar(),getchar()};
    for (auto& v:start.selectors) v=getchar();
    Edit edits[116];
    alternatives(5,edits);
    std::vector<Node> layer{{start,5,{}}};
    for (int depth=1;depth<=3;++depth) {
        int count=0;
        std::vector<int> witness;
        std::vector<Node> next;
        for (auto& from:layer) {
            Forecast predictor(response(from.m),from.bits);
            for (int k=0;k<116;++k) {
                auto m=from.m;
                edits[k].apply(m);
                int score=response(m),bits=from.bits;
                int fail=predictor.reject(score);
                if (fail) {
                    if (argc==3) continue;
                    m=from.m;
                    score=response(m);
                    if (fail!=omit) bits&=~(1<<(fail-1));
                } else {
                    for (int a=0;a<4;++a) {
                        int visited=predictor.visits[a];
                        if (visited && (visited&score)==visited) bits|=1<<a;
                    }
                }
                if (depth<3) {
                    next.push_back({m,bits,from.path});
                    next.back().path.push_back(k);
                }
                if (score==65535 || !(bits&(1<<(omit-1)))) continue;
                Forecast after(score,bits);
                bool all=true;
                for (int j=115;j>=0;--j) {
                    auto child=m;
                    edits[j].apply(child);
                    if (after.reject(response(child))!=omit) { all=false; break; }
                }
                if (all && ++count==1) {
                    witness=from.path;
                    witness.push_back(k);
                }
            }
        }
        layer.swap(next);
        printf("%d",count);
        for (auto x:witness) printf(" %d",x);
        puts("");
    }
}

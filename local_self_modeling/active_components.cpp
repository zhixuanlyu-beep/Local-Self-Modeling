#include "active_program.hpp"
#include <algorithm>
#include <cstdio>
#include <string>
#include <unordered_set>
#include <vector>

using Node = Program<5>;
using Code = decltype(Node::code);
struct Hash {
    size_t operator()(const Code& code) const {
        size_t h=1;
        for (auto v:code) h=h*31+v;
        return h;
    }
};

int mask(const Node& node) {
    int probes=0, missed=0;
    return node.receipts(probes,missed);
}

int main(int argc, char** argv) {
    std::string mode = argc==1 ? "veto" : argv[1];
    bool total = mode=="total", overwrite = mode=="overwrite";
    if (!total && !overwrite && mode!="veto") return 4;
    Node start;
    if (fread(start.code.data(),1,19,stdin)!=19) return 2;
    int required=mask(start);
    if (__builtin_popcount(required)!=14) return 3;
    putchar(required & 255);
    putchar(required >> 8);
    std::unordered_set<Code,Hash> seen{start.code};
    std::vector<Node> queue{start};
    std::vector<std::pair<int,int>> back{{-1,-1}};
    for (int i=0; i<int(queue.size()); ++i) {
        if (overwrite) {
            int probes=0, missed=0, gate=0;
            int successes=queue[i].receipts(probes,missed,&gate);
            required=successes & gate;
        }
        for (int edit=0; edit<116; ++edit) {
            Node v=queue[i];
            v.edit(edit);
            int bits=mask(v);
            if (total ? __builtin_popcount(bits)<14 : (bits & required)!=required) continue;
            if (bits==65535 || (overwrite && __builtin_popcount(bits)!=14)) {
                putchar(bits==65535 ? 'W' : 'L');
                std::vector<int> route{edit};
                for (int j=i; j; j=back[j].first) route.push_back(back[j].second);
                for (auto it=route.rbegin(); it!=route.rend(); ++it) putchar(*it);
                return 0;
            }
            if (!seen.insert(v.code).second) continue;
            if (seen.size()>65536) { putchar('?'); return 0; }
            queue.push_back(v);
            back.emplace_back(i,edit);
        }
    }
    putchar('C');
    std::vector<Code> ordered(seen.begin(),seen.end());
    std::sort(ordered.begin(),ordered.end());
    for (auto& code:ordered) fwrite(code.data(),1,19,stdout);
}

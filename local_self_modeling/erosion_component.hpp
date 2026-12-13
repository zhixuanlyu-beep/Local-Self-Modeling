#pragma once
#include <algorithm>
#include <array>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

// The first 19 bytes encode the cells and ports, byte 20 the forecast table.
struct Record {
    std::string code;
    int mask,parent,move;
};

template<class MachineType> int explore() {
    std::string initial(20,0);
    if (fread(initial.data(),1,20,stdin)!=20) return 2;
    std::vector<Record> queue;
    std::unordered_map<std::string,int> ids;
    queue.push_back({initial,MachineType(initial).score(),-1,-1});
    ids.emplace(initial,0);
    int counts[5]{};
    const int cap=2000000;
    const char* outcome="closed";
    std::vector<int> path;
    for (size_t k=0;k<queue.size();++k) {
        auto source=queue[k];
        MachineType m(source.code);
        for (int i=0;i<116;++i) {
            auto next=m;
            next.edit(i);
            int value=next.score(),bits=source.code[19];
            int address=m.predict(source.mask,value,bits);
            ++counts[address+1];
            // Keeping a contradicted bit leaves exactly the source state.
            if (address==1) continue;
            std::string code;
            if (address>=0) {
                code=source.code;
                code[19]^=1<<address;
                value=source.mask;
            } else code=next.encode(bits);
            if (!ids.emplace(code,queue.size()).second) continue;
            queue.push_back({code,value,int(k),i});
            if (value==65535) {
                outcome="perfect";
                for (int r=queue.size()-1;r>0;r=queue[r].parent) path.push_back(queue[r].move);
                std::reverse(path.begin(),path.end());
                break;
            }
            if (queue.size()>cap) { outcome="unknown"; break; }
        }
        if (!path.empty() || queue.size()>cap) break;
    }
    printf("%s %zu",outcome,queue.size());
    for (int n:counts) printf(" %d",n);
    for (int i:path) printf(" %d",i);
    putchar(10);
    for (auto& state:queue) {
        fwrite(state.code.data(),1,20,stdout);
        putchar(state.mask&255);
        putchar(state.mask>>8);
    }
    return 0;
}

// Independent, slower reference for N=5, k=3, n=4. Add one failure slot
// at a time to the full graph in each world. No block elimination or
// packed products. Print counts after each pair of slots.
#include <array>
#include <cstdint>
#include <iostream>

namespace {
using Mask = std::uint64_t;
constexpr int states = 5;
constexpr int count = 8*states;

struct Reachability {
    Mask reach[2][count]{};

    Reachability() {
        for (auto& graph : reach)
            for (int v = 0; v < count; ++v) graph[v] = Mask{1} << v;
    }

    bool insert(int r, int from, int to) {
        auto& graph = reach[r];
        if (graph[to] >> from & 1) return false;
        if (graph[from] >> to & 1) return true;
        for (Mask& row : graph)
            if (row >> from & 1) row |= graph[to];
        return true;
    }

    bool extend(int q, int g, int d, int flip, int after) {
        // t is the mismatch bit of the single restricted body.
        for (int r : {0, 1}) {
            bool need_wrong = d == r*g;
            int change = need_wrong ? -flip : flip;
            for (int t : {0, 1}) for (int e = 0; e <= 3; ++e) {
                int s = 8*q+4*t+e, base = 8*after+4*t+e;
                if ((need_wrong ? e > 0 : e < 3) && !insert(r, s, base+change)) return false;
                if (g == 0 && t == need_wrong && !insert(r, s, base+4*change)) return false;
            }
        }
        return true;
    }
};

struct Search {
    std::uint64_t prefixes[states+1]{};
    int targets[2*states]{};
    int sign;

    // All completed rows must be able to reach an unassigned row.
    bool open(int rows) const {
        unsigned seen = (1u << states)-(1u << rows);
        for (;;) {
            unsigned old = seen;
            for (int i = rows-1; i >= 0; --i)
                if ((seen >> targets[2*i] & 1) || (seen >> targets[2*i+1] & 1))
                    seen |= 1u << i;
            if (seen == old) return seen == (1u << states)-1;
        }
    }

    void recurse(int slot, int known, const Reachability& graph) {
        int q = slot/2, g = slot%2;
        if (!g) ++prefixes[q];
        if (q == states) return;
        for (int dest = 0; dest < states && dest <= known; ++dest) {
            targets[slot] = dest;
            if (g && q+1 < states && !open(q+1)) continue;
            for (int flip : {0, 1}) for (int d : {0, 1}) {
                if (!flip && dest == q) continue;
                if (q < 2 && d != q*(g ^ sign)) continue;
                Reachability next = graph;
                if (next.extend(q, g, d, flip, dest))
                    recurse(slot+1, known+(dest == known), next);
            }
        }
    }
};
} // namespace

int main() {
    for (int sign : {0, 1}) {
        Search run{};
        run.sign = sign;
        run.recurse(0, 2, Reachability{});
        std::cout << sign;
        for (auto v : run.prefixes) std::cout << " " << v;
        std::cout << std::endl;
    }
}

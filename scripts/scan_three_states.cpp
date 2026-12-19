// Incremental transitive closure over two indexed bodies in each relation.
// Partial cycles are permanent, regardless of future entries or success edits.
#include <array>
#include <cstdint>
#include <iostream>

using Table = std::array<int, 12>;
using Bits = std::uint16_t;
struct Closure {
    Bits reach[2][12]{};

    Closure() {
        for (auto& row : reach)
            for (int i = 0; i < 12; ++i) row[i] = 1u << i;
    }
    bool insert(int entry, int digit) {
        int q = entry/4, m = (entry/2) & 1, g = entry & 1;
        int a = digit & 1, bit = (digit/2) & 1, after = digit/4;
        for (int r : {0, 1}) {
            int z = (1-a) ^ (g*r);
            auto& row = reach[r];
            for (int other : {0, 1}) {
                int s = q*4+(m << z)+(other << (1-z));
                int t = after*4+(bit << z)+(other << (1-z));
                if ((row[t] >> s) & 1) return false;
                if ((row[s] >> t) & 1) continue;
                for (Bits& successors : row)
                    if ((successors >> s) & 1) successors |= row[t];
            }
        }
        return true;
    }
};

struct Experiment {
    Table table{};
    std::uint64_t partial[13]{};
    void branch(int depth, const Closure& base, int invert) {
        ++partial[depth];
        if (depth == 12) {
            for (int x : table) std::cout << x << ' ';
            std::cout << '\n';
            return;
        }
        int q = depth/4, m = (depth/2) & 1, g = depth & 1;
        for (int digit = 0; digit < 12; ++digit) {
            if (digit/2 == depth/2) continue;
            if (q == 0 && (digit & 1) != m) continue;
            if (q == 1 && (digit & 1) != (m ^ g ^ invert)) continue;
            Closure next = base;
            if (!next.insert(depth, digit)) continue;
            table[depth] = digit;
            branch(depth+1, next, invert);
        }
    }
};

int main() {
    for (int invert : {0, 1}) {
        Experiment experiment;
        experiment.branch(0, Closure(), invert);
        std::cerr << invert;
        for (auto count : experiment.partial) std::cerr << ' ' << count;
        std::cerr << '\n';
    }
}

// Both shared states, q=0 initially, n=k in {2,3}. Keep unreachable cycles.
// A table with changed success transitions cannot avoid a failure-only cycle.
// Conversely, success self-loops suffice if the reachable error graph is acyclic.
#include <array>
#include <cstdint>
#include <iostream>

using Table = std::array<int, 8>;

struct World {
    int n, labels, r;
    const Table& rule;
    // 0 unknown, 1 active, 2 all descendants checked
    std::array<std::uint8_t, 16> marks{};

    bool acyclic(int state) {
        auto& value = marks[state];
        if (value) return value == 2;
        value = 1;
        int q = state >> n;
        for (int i = 0; i < n; ++i) {
            int m = state >> i & 1;
            for (int g = 0; g < 2; ++g) {
                int edit = rule[4*q+2*m+g];
                if ((edit & 1) == (((labels >> i) & 1) ^ (r*g))) continue;
                int next = state ^ ((m ^ (edit >> 1 & 1)) << i) ^ ((q ^ (edit >> 2)) << n);
                if (!acyclic(next)) return false;
            }
        }
        value = 2;
        return true;
    }
};

int first_bad(const Table& rule, int n) {
    int bound = 3;
    // All bodies play both goals, so every permutation preserves the instance.
    for (int ones = 1; ones < n; ++ones) {
        for (int r = 0; r < 2; ++r) {
            World instance{n, (1 << ones)-1, r, rule};
            for (int budget = 0; budget < bound; ++budget) {
                for (int local = 0; local < (1 << n); ++local) {
                    if (__builtin_popcount(static_cast<unsigned>(local)) != budget) continue;
                    if (!instance.acyclic(local)) {
                        if (!budget) return 0;
                        bound = budget;
                        break;
                    }
                }
            }
        }
    }
    return bound;
}

struct Orientation {
    std::array<int, 6> slots;
    int r;
    std::array<int, 12> marks{};
    bool acyclic(int q, int e) {
        int& mark = marks[4*q+e];
        if (mark) return mark == 2;
        mark = 1;
        for (int g = 0; g <= 1; ++g) {
            int v = slots[2*q+g];
            int need = 1 ^ (v & 1) ^ (r*g);
            if (need ? e == 0 : e == 3) continue;
            int delta = (1-2*need)*((v >> 1) & 1);
            if (!acyclic(v/4, e+delta)) return false;
        }
        mark = 2;
        return true;
    }
};

int main() {
    for (int n : {2, 3}) {
        int counts[2][3]{}, example[2][3]{};
        for (int code = 0; code < (1 << 24); ++code) {
            Table rule{};
            for (int i = 0; i < 8; ++i) rule[i] = code >> (3*i) & 7;
            bool strip = true;
            for (int i : {0, 1, 4, 5}) strip &= (rule[i] ^ 3) == rule[i+2];
            int bound = first_bad(rule, n);
            for (int b = 0; b < bound; ++b) {
                for (int j = 0; j <= static_cast<int>(strip); ++j) {
                    if (counts[j][b]++ == 0) example[j][b] = code;
                }
            }
        }
        for (int j : {0, 1}) for (int b = 0; b < 3; ++b) {
            std::cout << n << " " << j << " " << b << " " << counts[j][b]
                      << " " << example[j][b] << "\n";
        }
    }
    // With three representatives at a blank start, the mismatch count is
    // exactly the number of label ones and can be either one or two.
    int count = 0, example = 0;
    for (int code = 0; code < 12*12*12*12*12*12; ++code) {
        int x = code;
        std::array<int, 6> slots{};
        for (int& v : slots) {
            v = x % 12;
            x /= 12;
        }
        bool finite = true;
        for (int r : {0, 1}) {
            Orientation world{slots, r};
            if (!world.acyclic(0, 1) || !world.acyclic(0, 2)) {
                finite = false;
                break;
            }
        }
        if (finite && count++ == 0) example = code;
    }
    std::cout << "3 2 0 " << count << " " << example << "\n";
}

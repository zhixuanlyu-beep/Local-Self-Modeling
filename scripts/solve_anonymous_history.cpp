// Search for an adversary against arbitrary deterministic history-dependent
// learners. The current local bit has been renamed to zero in both worlds.
// Print only exceptions to the default goal. Check with audit_anonymous_tree.py.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

using Byte = unsigned char;
// For each of the two labels: lower counts for total 0, total 1,
// eligible 0, eligible 1, and peak eligible occupancy.
using World = std::array<Byte, 10>;

struct Key {
    World a, b;
    Byte left;
    bool operator==(const Key& other) const {
        return a == other.a && b == other.b && left == other.left;
    }
};

struct Hash {
    std::size_t operator()(const Key& key) const {
        std::uint64_t h = key.left;
        for (int i = 0; i < 10; ++i) h = (73*h+key.a[i])*73+key.b[i];
        return h ^ (h >> 33);
    }
};

int bodies(const World& w) {
    return w[0]+w[1]+w[5]+w[6];
}

int representatives(const World& w) {
    return std::max<int>(w[4], 1)+std::max<int>(w[9], 1);
}

World edit(World w, int goal, int label, int flip) {
    int i = 5*label;
    if (!flip) {
        if (!w[i]) w[i] = 1;
        if (goal && !w[i+2]) w[i+2] = 1;
    } else {
        if (w[i]) --w[i];
        if (w[i+2]) --w[i+2];
        ++w[i+1];
        w[i+3] += goal;
        // The next requested value is exactly the value just written.
        for (int j : {0, 2, 5, 7}) std::swap(w[j], w[j+1]);
    }
    w[i+4] = std::max<int>(w[i+4], w[i+2]+w[i+3]);
    return w;
}

World relabel(World w) {
    for (int j = 0; j < 5; ++j) std::swap(w[j], w[j+5]);
    return w;
}

Key canonical(World a, World b, int left) {
    if (b < a) std::swap(a, b);
    World x = relabel(a), y = relabel(b);
    if (y < x) std::swap(x, y);
    if (x < a || (a == x && y < b)) {
        a = x;
        b = y;
    }
    return Key{a, b, static_cast<Byte>(left)};
}

int preferred(const Key& s) {
    return bodies(s.a) && ((!s.a[0] && !s.b[0]) || (!s.a[5] && !s.b[5]));
}

class Game {
    int n, k;
    // 0 and 1 are forcing goals. 2 denotes a losing state for the adversary.
    std::unordered_map<Key, Byte, Hash> table;
    bool fits(const World& w) const {
        return bodies(w) <= n && representatives(w) <= k;
    }

    bool can_force(const World& a, const World& b, int left) {
        // A feasible world with enough fresh bodies finishes with goal zero only.
        if ((fits(a) && bodies(a)+left <= n) || (fits(b) && bodies(b)+left <= n)) return true;
        if (!fits(a) || !fits(b)) return false;
        Key key = canonical(a, b, left);
        auto it = table.find(key);
        if (it != table.end()) return it->second != 2;
        int first = preferred(key);
        for (int g : {first, 1-first}) {
            bool ok = true;
            for (int action : {3, 1, 2, 0}) {
                int y = action / 2;  // unique correct answer opposite the command
                int flip = action % 2;
                if (!can_force(edit(key.a, g, y, flip), edit(key.b, g, y ^ g, flip), left-1)) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                table.emplace(key, g);
                return true;
            }
        }
        table.emplace(key, 2);
        return false;
    }

    // Keep the successful policy only. Mark used entries with bit 2.
    void collect(const World& a, const World& b, int left) {
        if ((fits(a) && bodies(a)+left <= n) || (fits(b) && bodies(b)+left <= n)) return;
        Key key = canonical(a, b, left);
        Byte& entry = table.at(key);
        if (entry & 4) return;
        if (entry > 1) throw std::logic_error("losing node in a certificate");
        int g = entry;
        entry |= 4;
        for (int y : {0, 1}) for (int f : {0, 1})
            collect(edit(key.a, g, y, f), edit(key.b, g, y ^ g, f), left-1);
    }

public:
    Game(int bodies, int eligible) : n(bodies), k(eligible) {}

    void print() {
        const int depth = n+std::min(n, 2*k)-(n == 2*k);
        if (!can_force(World{}, World{}, depth)) throw std::logic_error("no forcing tree");
        collect(World{}, World{}, depth);
        std::vector<std::array<Byte, 21>> exceptions;
        std::size_t nodes = 0;
        for (const auto& [key, entry] : table) {
            if (!(entry & 4)) continue;
            ++nodes;
            if ((entry & 1) == preferred(key)) continue;
            std::array<Byte, 21> packed{};
            packed[0] = key.left;
            std::copy(key.a.begin(), key.a.end(), packed.begin()+1);
            std::copy(key.b.begin(), key.b.end(), packed.begin()+11);
            exceptions.push_back(packed);
        }
        std::sort(exceptions.begin(), exceptions.end());
        std::cout << "{\"n\":" << n << ",\"k\":" << k << ",\"depth\":" << depth
                  << ",\"nodes\":" << nodes << ",\"exceptions\":[";
        bool comma = false;
        for (const auto& row : exceptions) {
            std::cout << (comma ? ",[" : "[") << int(row[0]);
            comma = true;
            for (int i = 1; i <= 20; ++i) std::cout << ',' << int(row[i]);
            std::cout << ']';
        }
        std::cout << "]}" << std::endl;
    }
};

int main() {
    for (int k = 2; k <= 8; ++k)
        for (int n : {2*k-2, 2*k-1, 2*k, 2*k+1})
            Game(n, k).print();
}

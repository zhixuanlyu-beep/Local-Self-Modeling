// Orientation-only controllers, N=5 states, 3 representatives, 1 restricted body.
// A block is an 8 by 8 Boolean relation on x=2*representative_errors+extra_error.
// Each occupied bit 8*x+y means that y can follow x. Numbering starts at zero.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {
using Block = std::uint64_t;
constexpr Block identity = 0x8040201008040201ULL;
constexpr Block column = 0x0101010101010101ULL;
constexpr int states = 5;

Block compose(Block left, Block right) {
    if (!left || !right) return 0;
    Block result = 0;
    for (int k = 0; k < 8; ++k) {
        Block rows = ((left >> k) & column)*255;     // bytes that can reach k
        Block destinations = ((right >> (8*k)) & 255)*column;
        result |= rows & destinations;
    }
    return result;
}

Block closure(Block paths) {
    // Non-reflexive transitive closure. A set diagonal bit is a cycle.
    if (!paths) return 0;
    for (int k = 0; k < 8; ++k) {
        Block rows = ((paths >> k) & column)*255;
        Block destinations = ((paths >> (8*k)) & 255)*column;
        paths |= rows & destinations;
    }
    return paths;
}

Block prepend(Block paths, int digit, int goal, int relation) {
    // Copy rows from the resulting count state. A flip of a representative
    // changes x by two, a flip of the extra body by one (without byte wrap).
    bool wrong = (digit & 1) == goal*relation;
    if (digit & 2) {
        Block rep = wrong ? paths << 16 : paths >> 16;
        Block spare = wrong ? ((paths << 8) & 0xff00ff00ff00ff00ULL)
                            : ((paths >> 8) & 0x00ff00ff00ff00ffULL);
        return rep | (goal ? 0 : spare);
    }
    // No flip. Goal zero can use any of the four bodies, goal one only a
    // representative. Exclude the empty boundary rows in the requested class.
    int shift = goal ? 16 : 8;
    return paths & (wrong ? (~Block{0} << shift) : (~Block{0} >> shift));
}

struct Paths {
    Block x[2][states][states]{};
    Paths() {
        for (auto& graph : x)
            for (int i = 0; i < states; ++i) graph[i][i] = identity;
    }
};

struct Option {
    int digit;
    Block back[2];
};

struct Search {
    std::uint64_t prefixes[states+1]{};
    std::uint64_t pairs[states]{};
    unsigned destinations[states]{};
    int sign;

    bool closed_subset(int q) const {
        // Iteratively remove rows having a successor outside the candidate.
        unsigned mask = (1u << (q+1))-1;
        while (mask) {
            unsigned next = mask;
            for (int i = 0; i <= q; ++i)
                if (destinations[i] & ~mask) next &= ~(1u << i);
            if (next == mask) return true;
            mask = next;
        }
        return false;
    }

    template<int q>
    void visit(const Paths& p, int known) {
        ++prefixes[q];
        // At entry, x[r][s][j] for j>=q gives paths from s to the first
        // unfinished row j. If s>=q, only its length-zero path is present.
        Option moves[2][4*states];
        int length[2]{};
        for (int g : {0, 1}) {
            // Slot zero can introduce one state before slot one.
            for (int v = 0; v < 4*std::min(states, known+1+g); ++v) {
                if (v/4 == q && !(v & 2)) continue;
                if (q < 2 && (v & 1) != q*(g ^ sign)) continue;
                Block a = prepend(p.x[0][v/4][q], v, g, 0);
                if (a & identity) continue;
                Block b = prepend(p.x[1][v/4][q], v, g, 1);
                if ((b | closure(a) | closure(b)) & identity) continue;
                moves[g][length[g]++] = {v, {a, b}};
            }
        }
        for (int i = 0; i < length[0]; ++i) for (int j = 0; j < length[1]; ++j) {
            const auto& a = moves[0][i];
            const auto& b = moves[1][j];
            int u = a.digit/4, v = b.digit/4;
            if (v > std::max(known, u+1)) continue;
            int next = std::max({known, u+1, v+1});
            destinations[q] = (1u << u) | (1u << v);
            if (q+1 < states && (next <= q+1 || closed_subset(q))) continue;
            ++pairs[q];
            Block loop[2];
            loop[0] = closure(a.back[0] | b.back[0]);
            if (loop[0] & identity) continue;
            loop[1] = closure(a.back[1] | b.back[1]);
            if (loop[1] & identity) continue;
            if constexpr (q+1 == states) {
                ++prefixes[states];
            } else {
                Paths after = p;
                for (int r : {0, 1}) for (int k = q+1; k < states; ++k) {
                    Block direct = prepend(p.x[r][u][k], a.digit, 0, r) |
                                   prepend(p.x[r][v][k], b.digit, 1, r);
                    Block leave = compose(identity | loop[r], direct);
                    after.x[r][q][k] = leave;
                    if (leave) for (int s = 0; s < q; ++s)
                        after.x[r][s][k] |= compose(p.x[r][s][q], leave);
                }
                visit<q+1>(after, next);
            }
        }
    }
};

void validate_blocks() {
    // Test every slot guard and transition on each one-bit basis matrix.
    for (int bit = 0; bit < 64; ++bit) for (int edit = 0; edit < 4; ++edit)
        for (int g : {0, 1}) for (int r : {0, 1}) {
            Block target = Block{1} << bit, expected = 0;
            int needed = 1 ^ (edit & 1) ^ (r*g);
            for (int x = 0; x < 8; ++x) {
                int e = x/2, t = x%2, step = (edit >> 1)*(1-2*needed);
                if (((needed ? e > 0 : e < 3) && x+2*step == bit/8) ||
                    (!g && t == needed && x+step == bit/8))
                    expected |= Block{1} << (8*x+bit%8);
            }
            if (prepend(target, edit, g, r) != expected)
                throw std::logic_error("incorrect slot transition");
        }
    for (int i = 0; i < 64; ++i) for (int j = 0; j < 64; ++j) {
        Block actual = compose(Block{1} << i, Block{1} << j);
        Block expected = (i%8 == j/8) ? Block{1} << (i/8*8+j%8) : 0;
        if (actual != expected) throw std::logic_error("incorrect composition");
    }
}
} // namespace

int main() {
    validate_blocks();
    for (int sign : {0, 1}) {
        Search search{};
        search.sign = sign;
        search.visit<0>(Paths{}, 2);
        std::cout << sign;
        for (auto v : search.prefixes) std::cout << " " << v;
        for (auto v : search.pairs) std::cout << " " << v;
        std::cout << std::endl;
    }
}

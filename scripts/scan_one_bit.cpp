// Independent exhaustive scan of the binary-state auxiliary update, C++17.
// Output fields are reference flags, auxiliary table and two worst path lengths.
#include <algorithm>
#include <array>
#include <iostream>

namespace {
constexpr int states = 128;
using Rule = std::array<int, 8>;
struct Move {
    int digit = -1;       // -1 for a fixed reference repair
    int destination = 0;
    int e = 0, d = 0;
};
struct Transitions {
    int count = 0;
    std::array<Move, 4> moves;
};

class Graph {
    std::array<Transitions, states> rows{};
    std::array<int, states> rank{};
    int visit(int s, const Rule &rule) {
        if (rank[s] != 0) return rank[s];
        rank[s] = -1;
        int height = 1;
        const auto &row = rows[s];
        for (int i = 0; i < row.count; ++i) {
            const auto &move = row.moves[i];
            int target = move.destination;
            if (move.digit >= 0) {
                const int edit = rule[move.digit];
                if (edit & 1) target ^= move.e;
                if (edit & 2) target ^= move.d;
                if (edit & 4) target ^= 64;
            }
            const int after = visit(target, rule);
            if (after < 0) return -1;
            height = std::max(height, 1 + after);
        }
        rank[s] = height;
        return height;
    }

public:
    Graph(int relation, int flags) {
        // The two anchor orientations are exchanged by permuting body indices.
        for (int s = 0; s < states; ++s) {
            auto &row = rows[s];
            for (int g : {1, 0}) {
                for (int b : {0, 1}) {
                    const int m = (s >> b) & 1;
                    const int address = 2 + 2*m + g;
                    const int a = (s >> address) & 1;
                    if (a == (b ^ (relation*g))) continue;
                    auto &move = row.moves[row.count++];
                    if (g == 0) {
                        move.destination = s ^ (1 << (m == a ? b : address));
                        const int j = 4 * (s >> 6) + 2*m + a;
                        if ((flags >> j) & 1) move.destination ^= 64;
                    } else {
                        move.digit = 4*(s >> 6) + 2*m + a;
                        move.e = 1 << b;
                        move.d = 1 << address;
                        move.destination = s;
                    }
                }
            }
        }
    }

    int maximum(const Rule &rule) {
        rank.fill(0);
        int height = 0;
        for (int s = 0; s < states; ++s) {
            const int h = visit(s, rule);
            if (h < 0) return -1;
            height = std::max(height, h-1);
        }
        return height;
    }
};
} // namespace

int main() {
    // A reference decoder configuration can only be corrected once per row.
    // Its flag edits cannot occur within an error cycle.
    constexpr int decoder_mask = 0x66;
    for (int flags = 0; flags < 256; ++flags) {
        if (flags & decoder_mask) continue;
        Graph copy(0, flags), invert(1, flags);
        int survived_copy = 0, survived_both = 0;
        Rule rule{};
        for (int code = 0; code < 5764801; ++code) {
            int packed = 0, value = code;
            for (int j = 0; j < 8; ++j) {
                rule[j] = 1 + (value % 7);
                packed |= rule[j] << (3*j);
                value /= 7;
            }
            const int left = copy.maximum(rule);
            if (left < 0) continue;
            ++survived_copy;
            const int right = invert.maximum(rule);
            if (right < 0) continue;
            ++survived_both;
            std::cout << flags << ' ' << packed << ' ' << left << ' ' << right << '\n';
        }
        std::cerr << flags << " " << survived_copy << " " << survived_both << std::endl;
    }
}

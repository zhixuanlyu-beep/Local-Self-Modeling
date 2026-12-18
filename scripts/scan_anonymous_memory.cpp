// Counts N=1,2 rules with finite error graphs. No assumptions about a preferred decoder.
// Digits are indexed by 4*q+2*m+g, with value a + 2*m' + 4*q' on a failure.
#include <algorithm>
#include <array>
#include <iostream>

struct Rule {
    std::array<int, 8> digits{};
    bool load(int code, int n) {
        for (int i = 0; i < 4*n; ++i) {
            int d = code % (4*n);
            code /= 4*n;
            // Any self-loop can be forced from some arbitrary initial assignment.
            if (d/2 == i/2) return false;
            digits[i] = d;
        }
        return true;
    }
};

class Arena {
    int count[2]{}, relation = 0;
    int memo[2][9][9]{};
    int dfs(const Rule &rule, int q, int x, int y) {
        int &h = memo[q][x][y];
        if (h) return h;
        h = -1;
        int rank = 1;
        for (int z : {0, 1}) {
            int ones = z ? y : x;
            for (int m : {0, 1}) {
                if ((m ? ones : count[z]-ones) == 0) continue;
                for (int g : {0, 1}) {
                    const int d = rule.digits[4*q+2*m+g];
                    if ((d & 1) == (z ^ (relation*g))) continue;
                    const int change = ((d >> 1) & 1)-m;
                    int child = dfs(rule, d >> 2, x+(z ? 0 : change), y+(z ? change : 0));
                    if (child < 0) return -1;
                    rank = std::max(rank, 1+child);
                }
            }
        }
        return h = rank;
    }

public:
    Arena(int k, int zero, int r) : count{zero, k-zero}, relation(r) {}

    int bound(const Rule &rule, int n) {
        int worst = 0;
        for (int q = 0; q < n; ++q)
            for (int x = 0; x <= count[0]; ++x)
                for (int y = 0; y <= count[1]; ++y) {
                    int value = dfs(rule, q, x, y);
                    if (value < 0) return -1;
                    worst = std::max(worst, value-1);
                }
        return worst;
    }
};

int assess(const Rule &rule, int n, int k) {
    int worst = 0;
    for (int zero = 1; zero < k; ++zero) {
        for (int r : {0, 1}) {
            int value = Arena(k, zero, r).bound(rule, n);
            if (value < 0) return -1;
            worst = std::max(worst, value);
        }
    }
    return worst;
}

int main() {
    for (int n : {1, 2}) {
        const int total = n == 1 ? 256 : 16777216;
        int retained = 0;
        for (int code = 0; code < total; ++code) {
            Rule rule;
            if (!rule.load(code, n)) continue;
            ++retained;
            for (int k = 2; k <= 4*n; ++k) {
                int cost = assess(rule, n, k);
                if (cost < 0) break;  // A previous obstruction extends by ignoring new bodies.
                std::cout << n << ' ' << k << ' ' << code << ' ' << cost << '\n';
            }
        }
        std::cerr << n << ' ' << total << ' ' << retained << '\n';
    }
}

// The immediate controller receives one bit. The cycle controllers only
// observe a vector of these bits. Command counts are write-only diagnostics.
#include "active_program.hpp"
#include <cstdio>
#include <cstdlib>

struct Noise {
    uint64_t state;
    uint64_t draw() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    template<int N> int edit() {
        constexpr uint64_t degree = N*(2*N+10)+4*(N-1);
        uint64_t x;
        do { x = draw(); } while (x < -degree % degree);
        return x % degree;
    }
};

template<int N>
bool trial(const Program<N>& p, int task, int& probes, int& timeouts) {
    const auto* ports = p.code.data()+3*N;
    typename Program<N>::State state{};
    for (int turn=0; turn<2; ++turn) {
        ++probes;
        int socket = state[4+ports[0]] & 1;
        int route = state[4+ports[1]] & 1;
        int effect = (task >> (3-socket)) & 1;
        state = p.tick(state, route == effect, 0);
        if (state[4+ports[2]] & 1) {
            int q = (task >> 1) & 1;
            state = p.tick(p.tick(state, 0, q), 0, q);
            state[3] = task & 1;
            int out = 3*ports[3];
            int bit = table(p.code[out+2], state[p.code[out]], state[p.code[out+1]]) & 1;
            return bit == ((task ^ (task >> (3-q))) & 1);
        }
    }
    ++timeouts;
    return false;
}

void emit(int value) {
    for (int shift=0; shift<32; shift+=8) putchar((value >> shift) & 255);
}

template<int N> int simulate(int rule, Noise rng, int limit) {
    Program<N> p;
    int probes=0, timeouts=0, proposals=0, commits=0, elapsed=0, confirmed=0;
    if (!rule) {
        int streak = 0;
        while (elapsed < limit) {
            bool success = trial(p, elapsed % 16, probes, timeouts);
            ++elapsed;
            if (success) {
                putchar(255);
                if (++streak == 16) { confirmed=elapsed; break; }
            } else {
                int move = rng.edit<N>();
                putchar(move);
                p.edit(move);
                ++proposals;
                ++commits;
                streak = 0;
            }
        }
    } else {
        Word protected_tasks = 0;
        while (elapsed < limit) {
            int move = rng.edit<N>();
            auto candidate = p;
            candidate.edit(move);
            Word bits = candidate.receipts(probes, timeouts);
            elapsed += 16;
            ++proposals;
            putchar(move); putchar(bits & 255); putchar(bits >> 8);
            if ((protected_tasks & ~bits) == 0) {
                p = candidate;
                ++commits;
                // bits below the least-significant zero form the new prefix.
                protected_tasks = rule == 1 ? bits : bits & ~(bits+1);
            }
            if (bits == 65535) { confirmed=elapsed; break; }
        }
    }
    for (auto value : p.code) putchar(value);
    for (int value : {elapsed, confirmed, proposals, commits, probes, timeouts}) emit(value);
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    int n=atoi(argv[1]), rule=atoi(argv[2]), limit=atoi(argv[4]);
    Noise rng{strtoull(argv[3], nullptr, 10)};
    if (rule<0 || rule>2 || limit<16 || limit>4194304 || limit%16) return 2;
    if (n==5) return simulate<5>(rule, rng, limit);
    if (n==8) return simulate<8>(rule, rng, limit);
    return 2;
}

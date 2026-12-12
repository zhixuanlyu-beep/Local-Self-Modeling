// Binary stdin: proposed edit ordinals. stdout: one receipt count per tested
// proposal followed by the retained cells (a,b,lut) and four output indices.
#include <array>
#include <cstdint>
#include <iostream>

using Word = uint16_t;
constexpr Word first = 0xff00, second = 0xf0f0, query = 0xcccc, goal = 0xaaaa;

Word table(int t, Word a, Word b) {
    Word lo = (-(t & 1) & ~b) | (-(t >> 1 & 1) & b);
    Word hi = (-(t >> 2 & 1) & ~b) | (-(t >> 3 & 1) & b);
    return (~a & lo) | (a & hi);
}

template<int N> struct Program {
    using State = std::array<Word, N+4>;
    std::array<unsigned char, 3*N+4> code{};

    void edit(int move) {
        constexpr int span = N+3, stride = 2*span+4;
        int index = move / stride, offset = move % stride;
        if (index >= N) {
            int port = move - stride*N;
            auto& bit = code[3*N + port/(N-1)];
            int x = port % (N-1);
            bit = x + (x >= bit);
        } else if (offset < 2*span) {
            auto& bit = code[3*index + offset/span];
            int x = offset % span;
            bit = x + (x >= bit);
        } else {
            code[3*index+2] ^= 1 << (offset - 2*span);
        }
    }

    State tick(State old, Word reply, Word address) const {
        old[1] = reply;
        old[2] = address;
        State next{};
        for (int i=0; i<N; ++i)
            next[4+i] = table(code[3*i+2], old[code[3*i]], old[code[3*i+1]]);
        return next;
    }

    int score() const {
        const auto* ports = code.data()+3*N;
        State state{};
        Word published = 0;
        for (int turn=0; turn<2; ++turn) {
            Word socket = state[4+ports[0]], action = state[4+ports[1]];
            Word effect = (socket & second) | (~socket & first);
            State next = tick(state, ~(effect ^ action), 0);
            for (int i=4; i<N+4; ++i)
                state[i] = (state[i] & published) | (next[i] & ~published);
            published |= state[4+ports[2]];
            if (published == 65535) break;
        }
        if (!published) return 0;
        state = tick(tick(state, 0, query), 0, query);
        state[3] = goal;
        int out = 3*ports[3];
        Word route = table(code[out+2], state[code[out]], state[code[out+1]]);
        Word effect = (query & second) | (~query & first);
        return __builtin_popcount(published & ~(route ^ effect ^ goal));
    }
};

template<int N> int run() {
    Program<N> current;
    int best = current.score();
    int move;
    while ((move = std::cin.get()) != EOF) {
        if (move >= N*(2*N+10)+4*(N-1)) return 2;
        auto proposed = current;
        proposed.edit(move);
        int value = proposed.score();
        std::cout.put(value);
        if (value >= best) {
            current = proposed;
            best = value;
        }
        if (best == 16) break;
    }
    for (auto value : current.code) std::cout.put(value);
    return 0;
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    switch (std::cin.get()) {
        case 5: return run<5>();
        case 8: return run<8>();
        default: return 2;
    }
}

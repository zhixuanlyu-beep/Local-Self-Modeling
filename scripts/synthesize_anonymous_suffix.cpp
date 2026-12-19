// Proof-producing safety search. See local_self_modeling/anonymous_prover.py.
// A vertex retains every nonempty suffix belief. At the start of each step,
// the environment can begin a new physical suffix with arbitrary contents.
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {
constexpr int cap = SUFFIX_CAP;
static_assert(1 <= cap && cap <= 30);
using Pair = std::uint32_t;
using History = std::array<Pair, cap>;
using Decision = std::array<int, 5>;

struct Side {
    Pair next[16], rename[4];
    int size;
};

struct HistoryHash {
    std::size_t operator()(const History& h) const {
        std::size_t value = 0;
        for (auto mask : h) {
            if (!mask) break;
            value = 1000003 * value + mask;
        }
        return value;
    }
};

// Each question at a live vertex watches one answer. Only when its
// destination is eliminated do we have to search for a replacement.
struct Vertex {
    const History* history;
    int parent = -1;
    int previous[2] = {-1, -1};
    int lost_on = -1;
    explicit Vertex(const History* value) : history(value) {}
};

struct Search {
    Pair count = 0;
    int budget = 0;
    bool orientation = false, follow = false;
    std::vector<Side> table;
    std::deque<Vertex> vertices;
    std::deque<int> pending;
    std::unordered_map<History, int, HistoryHash> index;
    std::unordered_map<std::uint64_t, std::array<signed char, cap+1>> endings;
    std::map<Decision, int> intern;
    std::vector<Decision> graph;
    std::unordered_map<std::uint64_t, int> prefix_ids, ending_ids;

    void read() {
        std::cin >> count >> budget >> orientation >> follow;
        if (count < 2 || count >= 65536 || budget < 1 || budget >= (1 << 30))
            throw std::runtime_error("invalid dimensions");
        table.resize(count);
        for (auto& row : table) {
            for (auto& col : row.next) {
                if (!(std::cin >> col) || col >= count) throw std::runtime_error("transition");
            }
            for (auto& col : row.rename) {
                if (!(std::cin >> col) || col >= count) throw std::runtime_error("rename");
            }
            if (!(std::cin >> row.size) || row.size < 0) throw std::runtime_error("size");
        }
    }

    Pair pack(Pair a, Pair b) const { return a*count+b; }

    Pair advance(Pair p, int q, int a) const {
        // The second relation toggles the correct command exactly at goal one.
        return pack(table[p/count].next[4*q+a], table[p%count].next[4*q+(a ^ (2*(q&1)))]);
    }

    // A renaming toggles the read/write bit (1), labels and commands (2),
    // or the two relations (4). The latter also toggles commands on goal one.
    Pair rename(Pair p, int t) const {
        Pair a = p/count, b = p%count;
        if (t & 4) std::swap(a, b);
        return pack(table[a].rename[t&3], table[b].rename[t&3]);
    }

    static int answer(int t, int q, int a) {
        return a ^ (t & 3) ^ (((t & 4) && (q & 1)) ? 2 : 0);
    }

    int normalize(History& h, int length, int last) const {
        // Make the last written bit zero. Among the four remaining symmetries,
        // choose the lexicographically first history, longest suffix first.
        unsigned options = 0x55u << (orientation ? 0 : last);
        for (int i=length-1; i>=0 && (options & (options-1)); --i) {
            unsigned tied = 0;
            Pair best = std::numeric_limits<Pair>::max();
            for (int t=0; t<8; ++t) {
                if (!(options & (1u << t))) continue;
                Pair v = rename(h[i], t);
                if (v < best) { tied = 0; best = v; }
                if (v == best) tied |= 1u << t;
            }
            options = tied;
        }
        int t = 0;
        while (!(options & (1u << t))) ++t;
        if (t) for (int j=0; j<length; ++j) h[j] = rename(h[j], t);
        return t;
    }

    int option(int q, int j) const {
        if (orientation) return (j ^ 1 ^ ((j&1) << 1));
        return ((q >> 1) ? 0 : 3) ^ ((j >> 1)+2*(j&1));
    }

    std::uint64_t end_key(Pair p, int last) const {
        return 2ull*p + ((follow && !orientation) ? last : 0);
    }

    // Can a controller avoid another 'left+1' failures on this fixed suffix?
    // Positive results only guide the search. A negative result stores a
    // question which forces failure for each command/write combination.
    bool escapes(Pair p, int left, int last) {
        if (!p) return true;
        if (left < 0) return false;
        auto& value = endings[end_key(p, last)][left];
        if (value) return value > 0;
        int start = (follow && !orientation) ? 2*last : 0;
        int stop = start+((follow || orientation) ? 2 : 4);
        for (int q=start; q<stop; ++q) {
            bool ok = false;
            for (int j=0; j<4; ++j) {
                int a = option(q, j);
                if (escapes(advance(p, q, a), left-1, a&1)) { ok = true; break; }
            }
            if (!ok) {
                value = -1-q;
                return false;
            }
        }
        value = 1;
        return true;
    }

    struct Extension {
        History h{};
        int length = 0;
        long long weight = 0;
        int renaming = 0;
        Pair forced = 0;
    };

    Extension extend(const History& old, int q, int a) {
        Extension next;
        Pair p = pack(1, 1);
        while (p) {
            p = advance(p, q, a);
            if (!p) break;
            if (next.length == cap) {
                next.forced = p;
                ++next.length;
                return next;
            }
            next.weight += table[p/count].size + table[p%count].size;
            next.h[next.length++] = p;
            p = old[next.length-1];
        }
        for (int j=next.length; j>0; --j) {
            if (!escapes(next.h[j-1], cap-j, a&1)) {
                next.forced = next.h[j-1];
                next.length = j;
                return next;
            }
        }
        next.renaming = normalize(next.h, next.length, a&1);
        return next;
    }

    int add(const History& history) {
        int id = static_cast<int>(vertices.size());
        auto entry = index.emplace(history, id);
        if (!entry.second) throw std::runtime_error("repeated insertion");
        vertices.emplace_back(&entry.first->first);
        pending.push_back(2*id);
        pending.push_back(2*id+1);
        return id;
    }

    int solve() {
        add(History{});
        while (!pending.empty()) {
            int key = pending.front();
            pending.pop_front();
            int id = key/2, q = key%2;
            auto& v = vertices[id];
            if (v.lost_on >= 0) continue;

            std::array<long long, 4> best = {2, 0, 0, 0};
            int child = -1;
            History fresh{};
            for (int j=0; j<4; ++j) {
                auto next = extend(*v.history, q, option(q, j));
                if (next.forced) continue;
                auto found = index.find(next.h);
                bool unknown = found == index.end();
                if (!unknown && vertices[found->second].lost_on >= 0) continue;
                std::array<long long, 4> score = {unknown, next.length, next.weight, j};
                if (score < best) {
                    best = score;
                    fresh = next.h;
                    child = unknown ? -1 : found->second;
                }
            }
            if (best[0] == 2) {
                v.lost_on = q;
                if (!id) return 0;
                for (int p=v.parent; p!=-1; p=vertices[p/2].previous[p%2])
                    pending.push_front(p);
            } else {
                if (child < 0) {
                    if (static_cast<int>(vertices.size()) >= budget) return 2;
                    child = add(fresh);
                }
                v.previous[q] = vertices[child].parent;
                vertices[child].parent = key;
            }
        }
        return 3;
    }

    int decision(const Decision& d) {
        auto entry = intern.emplace(d, static_cast<int>(graph.size()+1));
        if (entry.second) graph.push_back(d);
        return entry.first->second;
    }

    int ending(Pair p, int left, int t, int last) {
        if (!p) throw std::runtime_error("unrealizable ending");
        if (left < 0) return 0;
        auto id = (end_key(p, last)*32+left)*8+t;
        auto found = ending_ids.find(id);
        if (found != ending_ids.end()) return found->second;
        int q = -1-endings.at(end_key(p, last))[left];
        if (q < 0) throw std::runtime_error("unforced ending");
        int external = q ^ (2*(t&1));
        Decision row{external};
        for (int a=0; a<4; ++a) {
            int transformed = answer(t, external, a);
            row[1+a] = ending(advance(p, q, transformed), left-1, t, transformed&1);
        }
        return ending_ids[id] = decision(row);
    }

    int extract(int id, int t) {
        auto key = 8ull*id+t;
        auto pos = prefix_ids.emplace(key, -1);
        if (!pos.second) {
            if (pos.first->second < 0) throw std::runtime_error("cycle in derivation");
            return pos.first->second;
        }
        const auto& v = vertices.at(id);
        int q = v.lost_on;
        if (q < 0) throw std::runtime_error("open strategy");
        int external = q ^ (2*(t&1));
        Decision row{external};
        for (int a=0; a<4; ++a) {
            int transformed = answer(t, external, a);
            auto next = extend(*v.history, q, transformed);
            if (next.forced)
                row[1+a] = ending(next.forced, cap-next.length, t, transformed&1);
            else
                row[1+a] = extract(index.at(next.h), t ^ next.renaming);
        }
        return prefix_ids[key] = decision(row);
    }
};
}  // namespace

int main() {
    Search search;
    search.read();
    int result = search.solve();
    std::cerr << search.vertices.size() << " strategy positions\n";
    if (result) return result;
    int root = search.extract(0, 0);
    if (root != static_cast<int>(search.graph.size())) throw std::runtime_error("bad root");
    for (const auto& row : search.graph)
        std::cout << row[0] << ' ' << row[1] << ' ' << row[2] << ' '
                  << row[3] << ' ' << row[4] << '\n';
}

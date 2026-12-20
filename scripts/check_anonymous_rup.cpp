// Independent RUP verifier. Accept an addition only if the negated clause
// conflicts by unit propagation. No solver, RAT steps or trusted proof hints.
// Build with g++ -O3 -std=c++17. Usage: check formula.cnf proof [--binary].
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using Row = std::vector<int>;
using Failure = std::runtime_error;

struct Watch {
    unsigned id;
    int other;
};

class Database {
    const int n;
    std::vector<signed char> value;
    Row trail, seen;
    std::vector<Row> binary, longer;
    std::vector<std::vector<Watch>> watched;
    std::unordered_map<std::uint64_t, unsigned> deletable;
    bool inconsistent = false;

    // Deletions are optional. Losing a clause can only make a RUP check
    // harder. A fingerprint is never a reason to accept an addition.
    static std::uint64_t key(const Row& line) {
        std::uint64_t k = 0;
        for (int l : line) {
            std::uint64_t x = static_cast<std::uint32_t>(l);
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            k += x ^ (x >> 31);
        }
        return k;
    }
    void assign(int l) {
        if (value[n+l]) throw Failure("assignment already set");
        value[n+l] = 1;
        value[n-l] = -1;
        trail.push_back(l);
    }
    bool conflict(std::size_t head) {
        while (head < trail.size()) {
            int bad = -trail[head++];
            for (int l : binary[n+bad]) {
                if (value[n+l] < 0) return true;
                if (!value[n+l]) assign(l);
            }
            auto& list = watched[n+bad];
            std::size_t end = 0;
            for (std::size_t j = 0; j < list.size(); ++j) {
                Watch w = list[j];
                if (value[n+w.other] > 0) {
                    list[end++] = w;
                    continue;
                }
                auto& clause = longer[w.id];
                if (clause.empty()) continue;
                if (clause[0] == bad) std::swap(clause[0], clause[1]);
                if (clause[1] != bad) throw Failure("broken watch");
                int u = clause[0];
                if (value[n+u] > 0) {
                    list[end++] = {w.id, u};
                    continue;
                }
                std::size_t pos = 2;
                while (pos < clause.size() && value[n+clause[pos]] < 0) ++pos;
                if (pos < clause.size()) {
                    std::swap(clause[1], clause[pos]);
                    watched[n+clause[1]].push_back({w.id, u});
                    continue;
                }
                list[end++] = {w.id, u};
                if (value[n+u] < 0) {
                    while (++j < list.size()) list[end++] = list[j];
                    list.resize(end);
                    return true;
                }
                assign(u);
            }
            list.resize(end);
        }
        return false;
    }

public:
    explicit Database(int count) : n(count), value(2*n+1), seen(2*n+1),
        binary(2*n+1), watched(2*n+1) {}

    void process(const Row& line, bool input, bool del) {
        for (int l : line)
            if (!l || l < -n || l > n) throw Failure("invalid variable");
        if (inconsistent) return;
        if (del) {
            if (line.size() > 2) {
                auto it = deletable.find(key(line));
                if (it != deletable.end()) {
                    Row().swap(longer[it->second]);
                    deletable.erase(it);
                }
            }
            return;
        }
        Row live;
        live.reserve(line.size());
        bool trivial = false;
        for (int l : line) {
            if (value[n+l] > 0 || seen[n-l]) {
                trivial = true;
                break;
            }
            if (value[n+l] < 0 || seen[n+l]) continue;
            live.push_back(l);
            seen[n+l] = 1;
        }
        for (int l : live) seen[n+l] = 0;
        if (trivial) return;
        const auto fixed = trail.size();
        if (!input) {
            for (int l : live) assign(-l);
            if (!conflict(fixed)) throw Failure("negation does not unit-propagate to conflict");
            while (trail.size() > fixed) {
                int l = trail.back();
                trail.pop_back();
                value[n+l] = value[n-l] = 0;
            }
        }
        // Root assignments are permanent consequences, including those
        // obtained before a deletion, so propagation need not replay them.
        if (live.empty()) inconsistent = true;
        else if (live.size() == 1) {
            assign(live[0]);
            inconsistent = conflict(fixed);
        } else if (live.size() == 2) {
            binary[n+live[0]].push_back(live[1]);
            binary[n+live[1]].push_back(live[0]);
        } else {
            if (longer.size() >= std::numeric_limits<unsigned>::max())
                throw Failure("too many clauses");
            unsigned id = static_cast<unsigned>(longer.size());
            watched[n+live[0]].push_back({id, live[1]});
            watched[n+live[1]].push_back({id, live[0]});
            deletable[key(line)] = id;
            longer.push_back(std::move(live));
        }
    }
    bool contradiction() const { return inconsistent; }
};

static bool space(char c) { return c == ' ' || c == '\t' || c == '\r'; }

// One zero-terminated clause per line. Reject partial parses and trailing data.
static bool ascii(std::istream& in, Row& out, bool& del) {
    std::string s;
    if (!std::getline(in, s)) return false;
    const char *p = s.data(), *end = p+s.size();
    while (p < end && space(*p)) ++p;
    del = p < end && *p == 'd';
    if (del && (++p == end || !space(*p))) throw Failure("bad deletion");
    out.clear();
    while (true) {
        while (p < end && space(*p)) ++p;
        int x = 0;
        auto field = std::from_chars(p, end, x);
        if (field.ec != std::errc()) throw Failure("missing integer");
        p = field.ptr;
        if (p < end && !space(*p)) throw Failure("malformed integer");
        if (!x) break;
        out.push_back(x);
    }
    while (p < end && space(*p)) ++p;
    if (p != end) throw Failure("extra data");
    return true;
}

static bool binary(std::istream& in, Row& out, bool& del) {
    int op = in.get();
    if (op == EOF) return false;
    if (op != 'd' && op != 'a') throw Failure("bad binary operation");
    del = op == 'd';
    out.clear();
    while (true) {
        std::uint64_t v = 0;
        for (unsigned shift = 0; ; shift += 7) {
            int b = in.get();
            if (b == EOF || shift > 28) throw Failure("bad binary integer");
            v |= static_cast<std::uint64_t>(b & 127) << shift;
            if (b < 128) break;
        }
        if (!v) return true;
        if (v == 1 || v >> 32) throw Failure("bad binary literal");
        int x = static_cast<int>(v >> 1);
        out.push_back((v & 1) ? -x : x);
    }
}

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::uint64_t rows = 0, added = 0, erased = 0;
    try {
        if ((argc != 3 && argc != 4) || (argc == 4 && std::string(argv[3]) != "--binary"))
            throw Failure("usage: check formula.cnf proof [--binary]");
        std::ifstream cnf(argv[1]), proof(argv[2], std::ios::binary);
        std::string marker, name, rest;
        int n, total;
        if (!proof || !(cnf >> marker >> name >> n >> total) || marker != "p" || name != "cnf"
            || n < 1 || n > 10000000 || total < 0) throw Failure("invalid files or header");
        std::getline(cnf, rest);
        if (!std::all_of(rest.begin(), rest.end(), space)) throw Failure("bad CNF header");
        Database db(n);
        Row c;
        bool del = false;
        for (int i = 0; i < total; ++i) {
            if (!ascii(cnf, c, del) || del) throw Failure("invalid input clause");
            db.process(c, true, false);
        }
        if (cnf.peek() != EOF || cnf.bad()) throw Failure("invalid input length");
        bool empty = false;
        auto read = argc == 4 ? binary : ascii;
        while (read(proof, c, del)) {
            ++rows;
            if (!del && empty) throw Failure("addition after final clause");
            db.process(c, false, del);
            if (del) ++erased;
            else {
                empty = c.empty();
                ++added;
                if (added % 250000 == 0) std::cerr << "checked " << added << '\n';
            }
        }
        if (!proof.eof() || proof.bad() || !empty || !db.contradiction())
            throw Failure("missing final contradiction");
        std::cout << "VERIFIED " << n << " " << total << " " << added << " " << erased << '\n';
    } catch (const std::exception& e) {
        std::cerr << "rejected after " << rows << " proof operations: " << e.what() << '\n';
        return 1;
    }
}

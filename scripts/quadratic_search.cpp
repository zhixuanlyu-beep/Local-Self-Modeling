// Check weighted binary decision trees on a 16-address domain. C++17.
// One input state per record. All coset representatives and children have
// already been certified by quadratic_four.py. No graph library is used here.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef __BMI2__
#include <immintrin.h>
#endif

using namespace std;
constexpr int ALL = 65535, BASE = 13, ABSENT = -1000;
struct State {
    vector<int> rows;
    vector<pair<int,int>> edges;
    int upper, low7, low8;
};
using Layer = vector<State>;
array<Layer, 12> graph;

static void require(bool ok, const char *msg) {
    if (!ok) throw runtime_error(msg);
}

static unsigned pack(unsigned x, unsigned keep) {
#ifdef __BMI2__
    return _pext_u32(x, keep);
#else
    unsigned result = 0, bit = 1;
    for (; keep; keep &= keep-1, bit <<= 1)
        if (x & (keep & -keep)) result |= bit;
    return result;
#endif
}

// Adding a previous table to every possible answer permutes the remaining
// leaves with unchanged prices. Reduce on the *queried* columns only.
struct Projection {
    uint16_t pivots[11];
    int count = 0;
    unsigned free_columns;
    vector<int8_t> memo;
    int8_t &entry(int asked, int answers, const vector<int>& rows) {
        if (memo.empty()) {
            free_columns = asked;
            for (int row : rows) {
                int v = row & asked;
                for (int j=0; j<count; ++j)
                    if (v & (pivots[j] & -pivots[j])) v ^= pivots[j];
                if (v) {
                    pivots[count++] = v;
                    free_columns ^= v & -v;
                }
            }
            memo.resize(1u << __builtin_popcount(free_columns));
        }
        for (int j=0; j<count; ++j)
            if (answers & (pivots[j] & -pivots[j])) answers ^= pivots[j];
        return memo[pack(answers, free_columns)];
    }
};

class Decision {
    const State &state;
    vector<int> price;
    int highest, budget;
    vector<Projection> projections;

    bool feasible(int asked, int answers) {
        int8_t &cached = projections[asked].entry(asked, answers, state.rows);
        if (cached) return cached > 0;
        const int depth = __builtin_popcount(asked);
        const int left = ALL ^ asked;
        if (depth + highest >= budget || !left) {
            int largest = ABSENT, possible = 0;
            for (int add=left;; add=(add-1)&left) {
                const int p = price[answers | add];
                if (p != ABSENT) {
                    ++possible;
                    largest = max(largest, p);
                    // A further query would violate at least one deadline.
                    if (possible >= 2 && depth + largest >= budget) {
                        cached = -1;
                        return false;
                    }
                }
                if (!add) break;
            }
            // Every legal table is even, so at most 15 queries are needed.
            if (possible == 0 || (possible == 1 && depth + largest <= budget)
                    || largest + 15 <= budget) {
                cached = 1;
                return true;
            }
            if (possible == 1) {
                cached = -1;
                return false;
            }
        }
        for (int options=left; options; options &= options-1) {
            int bit = options & -options;
            if (feasible(asked | bit, answers) && feasible(asked | bit, answers | bit)) {
                cached = 1;
                return true;
            }
        }
        cached = -1;
        return false;
    }
public:
    Decision(const State &s, const vector<int> &child, int repeat, int limit)
        : state(s), price(ALL+1, ABSENT), highest(repeat), budget(BASE+limit) {
        // Expand complete cosets by direct addition, independently of the
        // projection reducer used for memoization.
        vector<int> words{0};
        for (int row : s.rows) {
            int length = words.size();
            for (int i=0; i<length; ++i) words.push_back(words[i]^row);
        }
        for (int word : words) price[word] = repeat;
        for (auto [rep, id] : s.edges) {
            int p = child.at(id);
            highest = max(highest, p);
            for (int word : words) {
                require(price[word^rep] == ABSENT, "overlapping cosets");
                price[word^rep] = p;
            }
        }
    }
    bool possible() {
        // A leaf of maximum price has at least 2^rank possible words of
        // that price. A binary tree cannot give all of them shorter paths.
        if (highest + int(state.rows.size()) > budget) return false;
        if (highest + 15 <= budget) return true;
        projections.resize(ALL+1);
        return feasible(0, 0);
    }
};

static void read_graph() {
    for (int r=1; r<=11; ++r) {
        int count;
        require(bool(cin >> count) && count>0, "missing layer");
        graph[r].resize(count);
        for (State &s : graph[r]) {
            s.rows.resize(r);
            for (int &v : s.rows) cin >> v;
            int n;
            require(bool(cin >> s.upper >> s.low7 >> s.low8 >> n) && n>=0, "bad state");
            s.edges.resize(n);
            for (auto &[x,y] : s.edges) require(bool(cin >> x >> y), "truncated edges");
        }
    }
    string extra;
    require(!(cin >> extra), "trailing data");
}

static int verify(int h) {
    bool upper = h == 0;
    int top = upper ? 11 : h+1;
    vector<int> values(graph[top].size(), 0);
    for (int r=top-1; r>=1; --r) {
        int n=graph[r].size();
        vector<int> next(n), valid(n);
        #ifdef _OPENMP
        #pragma omp parallel for num_threads(4) schedule(dynamic)
        #endif
        for (int i=0; i<n; ++i) {
            const State &s=graph[r][i];
            int v = upper ? s.upper : (h==7 ? s.low7 : s.low8);
            // Lower bounds only need the value from extending the span.
            // Any remaining task costs >=11 even with known coordinates.
            int repeat=upper ? v : -2*(h-r);
            Decision test(s,values,repeat,upper ? v : v-1);
            valid[i]=(test.possible()==upper);
            next[i]=v;
        }
        for (int i=0; i<n; ++i) if (!valid[i]) {
            cerr<<"Failed h="<<h<<" rank="<<r<<" state="<<i<<'\n';
            throw runtime_error("decision certificate rejected");
        }
        values.swap(next);
    }
    return values.at(0);
}

// Optional discovery pass. The verifier above does not rely on optimization
// or on this choice of conservative bounds for the intermediate states.
static void derive(int h) {
    int top = h ? h+1 : 11;
    vector<int> child(graph[top].size(), 0);
    for (int r=top-1; r>=1; --r) {
        int n=graph[r].size();
        vector<int> next(n);
        #ifdef _OPENMP
        #pragma omp parallel for num_threads(4) schedule(dynamic)
        #endif
        for (int i=0; i<n; ++i) {
            const State &s=graph[r][i];
            int highest=-100;
            for (auto [rep,j] : s.edges) highest=max(highest, child[j]);
            if (!h) {
                // Two additional questions suffice by global parity.
                int p=highest;
                while (p<highest+2 && !Decision(s,child,p,p).possible()) ++p;
                next[i]=p;
            } else {
                int p=highest+2;
                // A very low price on old words weakens a lower bound safely.
                while (p>highest-2 && Decision(s,child,-70,p-1).possible()) --p;
                next[i]=(p==highest-2 ? highest+r-BASE : p);
            }
        }
        cout<<h<<" "<<r;
        for (int v:next) cout<<" "<<v;
        cout<<endl;
        child.swap(next);
    }
}

// A separate small-instance recursion. No quotient states, no projection
// caching, and no pruning by a budget. Exercise both acceptance and rejection.
static int direct(const vector<pair<int,int>>& words, int columns) {
    if (words.size()==1) return words.front().second;
    int best=100;
    for (int m=columns; m; m&=m-1) {
        int bit=m&-m;
        vector<pair<int,int>> halves[2];
        for (auto item : words) halves[bool(item.first & bit)].push_back(item);
        if (halves[0].empty() || halves[1].empty()) continue;
        best=min(best,1+max(direct(halves[0],columns^bit),direct(halves[1],columns^bit)));
    }
    return best;
}

static void crosscheck() {
    mt19937 random(421);
    for (int t=0; t<80; ++t) {
        int n=3+random()%4, mask=(1<<n)-1;
        State g{};
        g.rows={3<<(16-n)};
        vector<int> prices;
        int self=int(random()%9)-4;
        vector<pair<int,int>> words{{0,self},{3,self}};
        for (int i=2; i<=mask; i+=2) {
            if (__builtin_parity(i) || !(random()%3)) continue;
            int p=int(random()%9)-4;
            g.edges.emplace_back(i<<(16-n),prices.size());
            prices.push_back(p);
            words.emplace_back(i,p);
            words.emplace_back(i^3,p);
        }
        if (g.edges.empty()) { --t; continue; }
        int v=direct(words,mask);
        require(Decision(g,prices,self,v-BASE).possible(),"false rejection");
        require(!Decision(g,prices,self,v-BASE-1).possible(),"false acceptance");
    }
}

int main(int argc, char **argv) {
    try {
        if (argc==2 && string(argv[1])=="--crosscheck") {
            crosscheck();
            cout<<"Verified 80 small weighted decision problems"<<endl;
            return 0;
        }
        read_graph();
        if (argc==2 && string(argv[1])=="--derive") {
            for (int h : {0,7,8}) derive(h);
            return 0;
        }
        require(argc==1,"expected no argument, --derive or --crosscheck");
        for (int h : {0,7,8}) {
            int value=verify(h);
            cout<<h<<" "<<value<<endl;
        }
        return 0;
    } catch (const exception &e) {
        cerr<<e.what()<<'\n';
        return 1;
    }
}

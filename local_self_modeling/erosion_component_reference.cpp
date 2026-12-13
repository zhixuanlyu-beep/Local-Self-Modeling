#include "erosion_component.hpp"
#include "erosion_low_reference.hpp"

Edit moves[116];
struct Other : Machine {
    int table;
    explicit Other(const std::string& s) {
        int k=0;
        for (int i=0;i<5;++i) {
            nodes[i]={s[k],s[k+1],s[k+2]};
            k+=3;
        }
        for (auto& x:selectors) x=s[k++];
        table=s[19];
    }
    void edit(int i) { moves[i].apply(*this); }
    int score() const { return ::response(*this); }
    int predict(int a,int b,int& t) const {
        Forecast f(a,table);
        int failure=f.reject(b);
        if (failure) return failure-1;
        for (int j=0;j<4;++j) if (f.visits[j] && !(f.visits[j]&~b)) t|=1<<j;
        return -1;
    }
    std::string encode(int t) const {
        std::string s;
        for (int i=0;i<5;++i) {
            s+=char(nodes[i].left); s+=char(nodes[i].right); s+=char(nodes[i].code);
        }
        for (int x:selectors) s+=char(x);
        s+=char(t);
        return s;
    }
};
int main() { alternatives(5,moves); return explore<Other>(); }

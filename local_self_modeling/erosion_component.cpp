#include "erosion_component.hpp"
#include "erosion_low.hpp"

struct Direct : Circuit {
    explicit Direct(const std::string& s) { std::copy_n(s.begin(),19,code.begin()); }
    int score() const { return mask(*this); }
    int predict(int a,int b,int& t) const { return update(a,b,t); }
    std::string encode(int t) const { return std::string(code.begin(),code.end())+char(t); }
};
int main() { return explore<Direct>(); }

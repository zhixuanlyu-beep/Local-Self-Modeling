#include "erosion_low.hpp"
bool silent(const Circuit& p) {
    int probes=0,timeouts=0;
    p.receipts(probes,timeouts);
    return timeouts==16;
}
#include "route_directed_search.hpp"

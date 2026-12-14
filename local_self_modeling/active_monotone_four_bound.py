"""Relax the causal graph of a four-cell delayed binary decoder."""

from itertools import product

from .active_monotone_five_bound import gate
from .evidence import check_replay
from .joint_emergence import protocol
from .query_policy import source

STUDY = "active-monotone-four-bound"


def masks(u,x,l,y,b,z):
    first = (240 if u&3==2 else 15,255*(l&1),255*(b&1),0,255)
    second = (gate(first[x],204,u),gate(first[y],0,l),gate(first[1],first[z],b))
    left = gate(second[y],170,l)
    carry = gate(second[x],0,u) if z==0 else gate(second[1],second[2],b)
    return gate(left,carry,b)


def scalar(u,x,l,y,b,z):
    def apply(table,i,j):
        return (table//(2**(2*i+j)))%2
    d = 0
    for s,r,q in product(range(2),repeat=3):
        one = (apply(u,0,s),l%2,b%2,0,1)
        two = (apply(u,one[x],r),apply(l,one[y],0),apply(b,one[1],one[z]))
        three = (apply(u,two[x],0) if x<3 else None,apply(l,two[y],q),apply(b,two[1],two[z]))
        d |= apply(b,three[1],three[z])<<(4*s+2*r+q)
    return d


def build(audit):
    special = source("active-monotone-five-self")["missing"]
    carry = source("active-monotone-one-carry")["rows"]
    results = []
    for f,prior in zip((2,1),carry,strict=True):
        check_replay([prior["sign"],prior["unresolved"]],[f,[]],"five-cell upper bound")
        tally = [0]*256
        for z in (0,2):
            for args in product(range(f,16,4),range(5 if z else 3),range(16),range(3),range(16)):
                tally[(scalar if audit else masks)(*args,z)] += 1
        excluded = [d for d in range(256) if len({(d>>i)&3 for i in (0,2,4,6)})>=3
                    and not tally[d] and not tally[255-d]]
        results.append(dict(sign=f,counts=tally,excluded=excluded,
                            special=sorted(set(excluded)&set(special))))
    return dict(protocol(STUDY),rows=results)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"single-signal four-node bound")
    return sum(sum(row["counts"]) for row in report["rows"])

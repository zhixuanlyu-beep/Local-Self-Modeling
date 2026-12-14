"""Separate label capacity from shared first-step constant requirements."""

from itertools import product

from .active_monotone_five_code import BITS, circuit, evaluate, scalar, tick
from .evidence import check_replay
from .joint_emergence import protocol
from .query_policy import source

STUDY = "active-monotone-five-constants"


def build(audit):
    counts = [[0]*4 for _ in range(256)]
    first = [[None]*4 for _ in range(256)]
    for args in product(range(4),range(4),range(2,16,4),range(1,16,4),
                        range(4),range(16),BITS,range(16)):
        d = scalar(circuit(args)) if audit else evaluate(args)
        k = (args[5]&1)*2+(args[7]&1)
        counts[d][k] += 1
        if first[d][k] is None:
            first[d][k] = circuit(args)
    prior = source("active-monotone-five-feedback")["rows"]
    rows = []
    for d,tally in enumerate(counts):
        check_replay(tally[1]+tally[2],prior[d]["count"],"opposite subset")
        solutions = []
        for h,c in product(range(16),BITS):
            found = None
            for flip,k in product(BITS,range(4)):
                nodes = first[d^(255*flip)][k]
                if not nodes:
                    continue
                out = h if not flip else (h>>2)|((h&3)<<2)
                if len({k//2,k%2,c,out&1})==2:
                    found = [flip,k]
                    break
            solutions.append(found)
            if audit and found:
                plan = nodes[:-1]+[[7,3,out]]
                for s,r,q in product(BITS,repeat=3):
                    state = tick(plan,[0]*5,s)
                    check_replay(state,[s,1-s,k//2,k%2,out&1],"first values")
                    state = tick(plan,tick(plan,tick(plan,state,r),q=q),q=q)
                    label = (d>>(4*s+2*r+q))&1
                    for g in BITS:
                        check_replay(tick(plan,state,g=g)[4],h>>(2*label+g)&1,"command")
        rows.append(dict(labels=d,counts=tally,first=first[d],solutions=solutions))
    return dict(protocol(STUDY),rows=rows)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"constant resources and output orientation")
    return sum(sum(r["counts"]) for r in report["rows"])

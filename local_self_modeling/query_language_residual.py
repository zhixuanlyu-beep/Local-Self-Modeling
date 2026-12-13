"""Synchronize four copies of a finite transducer on the same query symbol."""

from hashlib import sha256
from struct import Struct

from .query_language import check_replay, protocol, root, scalar, source, trial, winners

STUDY = "query-language-residual"
CAP = 2000000
ROW = Struct("<IIIBB")


def tables(row,audit):
    cells,wires = row["cells"],row["outputs"]
    if audit:
        start = bytes(sum(x<<k for k,x in enumerate(trial(cells,wires,i*4,0)[1]["frozen"]))
                      for i in range(4))
    else:
        columns = root(row)
        start = bytes(sum(((x>>i)&1)<<k for k,x in enumerate(columns)) for i in range(4))
    def tick(state,q,g):
        if audit:
            bits = [(state>>k)&1 for k in range(8)]
            updated = scalar(cells,bits,q,g)
            return sum((x&1)<<i for i,x in enumerate(updated))
        ports = (state<<4)+(q<<2)+(g<<3)
        return sum(((lut >> (2*(ports>>a&1)+(ports>>b&1)))&1)<<k
                   for k,(a,b,lut) in enumerate(cells))
    delta = [bytes(tick(s,q,0) for s in range(256)) for q in range(2)]
    output = [bytes(tick(s,0,g)>>wires[3]&1 for s in range(256)) for g in range(2)]
    return start,delta,output


def extend(row,prior,audit,cap=CAP):
    start,delta,output = tables(row,audit)
    ids = {start:0}
    states = [start]
    words = [1]  # binary sentinel retains leading zeros
    blocks = []
    digest = sha256()
    first,positive = [None]*16,[None]*16
    cuts = 0
    first_cut = None
    def label(state,g):
        x = state.translate(output[g])
        return x[0]+2*x[1]+4*x[2]+8*x[3]
    for i,state in enumerate(states):
        x,y = label(state,0),label(state,1)
        if x+y==15 and first[x] is None:
            first[x] = bin(words[i])[3:]
        edges = []
        for q in range(2):
            child = state.translate(delta[q])
            path = words[i]*2+q
            a = label(child,0)
            if positive[a] is None and label(child,1)+a==15:
                positive[a] = bin(path)[3:]
            if child not in ids:
                if len(states)<cap:
                    ids[child] = len(states)
                    states.append(child)
                    words.append(path)
                else:
                    cuts += 1
                    if first_cut is None:
                        first_cut = [i,q]
            edges.append(ids.get(child,0xffffffff))
        if i<len(prior):
            cols = [sum((v>>k&1)<<j for j,v in enumerate(state)) for k in range(8)]
            old_edges = [z if z<len(prior) else None for z in edges]
            check_replay([cols,x,y,*old_edges],prior[i],"original graph prefix")
        digest.update(ROW.pack(int.from_bytes(state,"little"),*edges,x,y))
        if i%4096==4095:
            blocks.append(digest.hexdigest())
            digest = sha256()
    if len(states)%4096:
        blocks.append(digest.hexdigest())
    check_replay(len(prior)<=len(states),True,"entire original prefix")
    return dict(states=len(states),cuts=cuts,first_cut=first_cut,blocks=blocks,
                first=first,nonempty=positive,depth=words[-1].bit_length()-1)


def build(audit):
    records = source("query-language")["runs"]
    prior, = [r for r in records if not r["closed"]]
    row, = [r for r in winners() if len(r["cells"])==8 and r["seed"]==138]
    check_replay([prior["size"],prior["seed"]],[8,138],"only residual case")
    result = extend(row,prior["graph"],audit)
    return dict(protocol(STUDY),seed=138,size=8,result=result)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"packed residual closure")
    return report["result"]["states"]

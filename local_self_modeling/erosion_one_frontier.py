"""Search for closed recurrent classes when positive address one persists."""

from collections import deque
from functools import lru_cache
from hashlib import sha256
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_persistence import compile_walk
from .erosion_address_trap import (EDITS, change, check_replay, feedback, protocol,
                                   reference, scalar, score, variant)
from .validation import canonical_json

STUDY = "erosion-one-frontier"


def decode(code):
    return tuple(tuple(code[k:k+3]) for k in range(0,15,3)),tuple(code[15:])


def search(binary,seed,audit):
    raw = check_output([binary,"1","1",str(seed),"65536","blocks"])
    width = 1024*5+19
    check_replay(len(raw),64*width+20,"complete walk")
    learn = reference if audit else feedback
    measure = lru_cache(32768)(scalar if audit else score)

    def edit(p,i):
        if audit:
            nodes,wires = change(list(map(list,p[0])),list(p[1]),i)
            return tuple(map(tuple,nodes)),tuple(wires)
        return variant(*p,i)

    def edges(p,t):
        before = measure(p)
        for i in EDITS:
            q = edit(p,i)
            value = measure(q)
            j,after = learn(t,before,value)
            yield q,value,j,after

    report = dict(seed=seed,sha256=sha256(raw).hexdigest(),degrees=[],outcome="absent")
    best = 117
    for k in range(1,65):
        code = raw[k*width-19:k*width]
        p,t = decode(code),raw[k*width-20]
        degree = None
        if t&2 and measure(p)!=65535:
            degree = sum(j!=1 for _,_,j,_ in edges(p,t))
            if degree<best:
                best = degree
                report.update(prefix=k*1024,code=list(code),table=t,degree=best)
        report["degrees"].append(degree)
    if best==117:
        return report
    start = decode(report["code"]),report["table"]
    queue = deque([start])
    ids = {start:0}
    graph = []
    outcome = "closed"
    while queue and outcome=="closed":
        p,t = queue.popleft()
        row = []
        graph.append(row)
        for q,value,j,after in edges(p,t):
            targets = [(q,after)] if j is None else [(p,t)]
            if j is not None and j!=1:
                targets.append((p,t^(1<<j)))
            for state in targets:
                if state not in ids:
                    ids[state] = len(ids)
                    queue.append(state)
            row.append([value,j,*[ids[x] for x in targets]])
            if j is None and value==65535:
                outcome = "perfect"
            elif len(ids)>512:
                outcome = "unknown"
            if outcome!="closed":
                break
    report.update(outcome=outcome,size=len(ids),edges=sum(map(len,graph)),
                  graph_sha256=sha256(canonical_json(graph)).hexdigest())
    if outcome=="closed":
        report["graph"] = graph
    measure.cache_clear()
    return report


def build(audit):
    with TemporaryDirectory() as folder:
        binary = compile_walk(folder,"erosion_low_reference.cpp" if audit else "erosion_low.cpp")
        runs = [search(binary,seed,audit) for seed in range(32)]
        closed = [x for x in runs if x["outcome"]=="closed"]
        if closed:
            sample = min(closed,key=lambda x:x["size"])
            raw = check_output([binary,"1","1",str(sample["seed"]),str(sample["prefix"]),"blocks"])
            program = ([[0,0,0] for _ in range(5)],[0]*4)
            table = old = pos = 0
            for i in range(sample["prefix"]):
                q = change(*program,raw[pos])
                value = scalar(q)
                j,table = reference(table,old,value)
                if j is None:
                    program,old = q,value
                elif j!=1:
                    table ^= 1<<j
                check_replay(list(raw[pos+1:pos+5]),[value%256,value//256,0 if j is None else j+1,table],
                             "scalar path")
                pos += 5
                if (i+1)%1024==0:
                    check_replay(list(raw[pos:pos+19]),sum(program[0],[])+program[1],"block")
                    pos += 19
            check_replay(sum(program[0],[])+program[1],sample["code"],"entrance")
    return dict(protocol(STUDY),runs=runs)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"frontier walk and closure")
    return sum(x.get("edges",0) for x in report["runs"])

"""Reachable failures under arbitrary erosion except at address three."""

from collections import deque
from hashlib import sha256

from .erosion_address_trap import (EDITS, change, check_replay, feedback, protocol,
                                   reference, scalar, score, variant)
from .joint_emergence import ROOT
from .validation import read_validation

STUDY = "erosion-prefix-trap"


def build(audit):
    source = ROOT/"results/active-cell-locks.json.gz"
    entry = read_validation(source)["prefix"][-1]["from_blank"]
    def edit(p,i):
        if not audit:
            return variant(*p,i)
        nodes,wires = change(list(map(list,p[0])),list(p[1]),i)
        return tuple(map(tuple,nodes)),tuple(wires)

    measure,learn = (scalar,reference) if audit else (score,feedback)
    p = (((0,0,0),)*5,(0,)*4)
    table = 0
    path = []
    for i in entry:
        child = edit(p,i)
        j,table = learn(table,measure(p),measure(child))
        check_replay(j,None,"accepted assembly")
        p = child
        path.append([i,measure(p),table])
    check_replay((measure(p),table),(16383,4),"end of assembly")
    for i in EDITS:
        child = edit(p,i)
        if measure(child)==16383 and learn(table,16383,16383)==(None,14):
            path.append([i,16383,14])
            break
    else:
        raise ValueError("no training neighbor")
    start = child,14
    pending = deque([start])
    ids = {start:0}
    rows = []
    escape = None
    while pending and escape is None:
        program,t = pending.popleft()
        old = measure(program)
        edges = []
        for i in EDITS:
            candidate = edit(program,i)
            value = measure(candidate)
            j,trained = learn(t,old,value)
            if j is None:
                targets = [(candidate,trained)]
            else:
                targets = [(program,t)]
                if j!=3:
                    targets.append((program,t^(1<<j)))
            successors = []
            for target in targets:
                if target not in ids:
                    ids[target] = len(ids)
                    pending.append(target)
                successors.append(ids[target])
            edges.append([value,j,*successors])
            if j is None and value==65535:
                escape = [len(rows),i]
                break
        rows.append(dict(cells=list(map(list,program[0])),outputs=list(program[1]),
                         mask=old,table=t,edges=edges))
    return dict(protocol(STUDY),source=sha256(source.read_bytes()).hexdigest(),
                path=path,states=rows,escape=escape)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"all erosion branches")
    return sum(len(r["edges"]) for r in report["states"])

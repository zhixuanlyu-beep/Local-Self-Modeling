"""Exact path counts after merging equal circuit and forecast states."""

from functools import lru_cache

from .erosion_address_trap import (EDITS, change, check_replay, feedback, protocol,
                                   reference, scalar, score, variant)

STUDY = "erosion-address-depth"


def build(audit):
    def edit(program,i):
        if not audit:
            return variant(*program,i)
        cells,outputs = change(list(map(list,program[0])),list(program[1]),i)
        return tuple(map(tuple,cells)),tuple(outputs)

    measure = lru_cache(None)(scalar if audit else score)
    learn = lru_cache(None)(reference if audit else feedback)
    blank = (((0,0,0),)*5,(0,)*4)
    states = {(blank,0):[1,[]]}
    layers = []
    for _ in range(3):
        following = {}
        for (program,table),(count,path) in states.items():
            old = measure(program)
            for move in EDITS:
                candidate = edit(program,move)
                address,trained = learn(table,old,measure(candidate))
                if address is None:
                    key = candidate,trained
                    if key not in following:
                        following[key] = [0,path+[move]]
                    following[key][0] += count
        states = following
        layers.append(dict(states=len(states),accepted=sum(v[0] for v in states.values()),
                           perfect=sum(v[0] for (p,_),v in states.items() if measure(p)==65535)))
    traps = [[] for _ in range(4)]
    witnesses = [None]*4
    for (program,table),(count,path) in states.items():
        if not table or measure(program)==65535:
            continue
        old = measure(program)
        neighborhood = []
        address = None
        for move in EDITS:
            candidate = measure(edit(program,move))
            j,_ = learn(table,old,candidate)
            if j is None or (address is not None and j!=address):
                break
            address = j
            neighborhood.append(candidate)
        else:
            traps[address].append(dict(cells=list(map(list,program[0])),outputs=list(program[1]),
                                       table=table,mask=old,count=count,path=path))
            if witnesses[address] is None:
                witnesses[address] = neighborhood
    measure.cache_clear()
    return dict(protocol(STUDY),layers=layers,traps=traps,witnesses=witnesses,
                totals=[sum(r["count"] for r in rows) for rows in traps])


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"merged paths and independent scalar neighborhoods")
    return len(EDITS)**3

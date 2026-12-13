"""Drive the write destination by existing window bits instead of a fresh draw."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import comb, prod
from tempfile import TemporaryDirectory

from .erosion_permission_bound import path, source
from .permission_origin import PAIRS, SEEDS, check_replay, compile_walk, experiment, protocol
from .permission_routing import obstruction, paths, ORDER

STUDY = "permission-window"
RULES = ("low","high","constant")


def image_counts(audit):
    if audit:
        def onto(k):
            return sum((-1)**(k-j)*comb(k,j)*j**16 for j in range(k+1))
        values = [onto(mask.bit_count()) for mask in range(16)]
    else:
        values = [1]+[0]*15
        for _ in range(16):
            updated = [0]*16
            for mask,n in enumerate(values):
                for j in range(4):
                    updated[mask|1<<j] += n
            values = updated
    check_replay(sum(values),4**16,"all window functions")
    return values


def acquisition(route,audit):
    from .erosion_address_trap import feedback, reference, scalar, score, variant, change
    # From the address-2 entrance, use a fresh W for each slot. No W
    # already bound to slot 2 can equal a different slot's representative.
    p,history = path([0,18,0])
    check_replay(history[-1][3:],[0,4,0],"anchor")
    if audit:
        child = change(list(map(list,p[0])),list(p[1]),0)
        result = reference(4,0,scalar(child))
    else:
        result = feedback(4,0,score(variant(*p,0)))
    check_replay(result,(2,4),"repeatable veto")
    choices = [[w for w in range(16) if route[w]==j] for j in range(4)]
    total = complete = worst = 0
    for target in product(*[[None]+ws for ws in choices]):
        held = [None]*4
        parameter = 0
        steps = 3
        for w in target:
            if w is not None:
                steps += (parameter^w).bit_count()+1
                parameter = w
                check_replay(held[2]!=w,True,"no premature erosion")
                held[route[w]] = w
        check_replay(held,list(target),"requested bindings")
        total += 1
        complete += None not in held
        worst = max(worst,steps)
    sizes = list(map(len,choices))
    check_replay((total,complete),(prod(1+s for s in sizes),prod(sizes)),"all symbolic maps")
    return dict(route=route,sizes=sizes,total=total,complete=complete,longest=worst)


def theory(audit):
    seeds = paths()
    examples = {}
    for address in ORDER:
        # When address 2 is covered, choose one of its preimages for
        # the pair of contradictions in the 0/3 constructions.
        words = range(16) if address in (0,3) else (0,)
        component = obstruction(address,seeds[address],audit)
        rows = [dict(word=word) for word in words]
        rows[0]["component"] = component
        for word in words:
            # With gate zero, only the parameter differs from the constant-W replay.
            if address in (0,3):
                prefix = seeds[address][:-2] if address==3 else seeds[address][:-3]
                switches = [120+k for k in range(4) if word>>k&1]
                original,_ = path(prefix)
                adjusted,history = path(prefix+switches)
                check_replay(adjusted,original,"unchanged program")
                check_replay(history[-1][5],word,"destination choice")
                event = component["events"][len(prefix)-1]
                check_replay(history[-1][3:5],[event[1],event[3]],"mask and prediction unchanged")
        examples[str(address)] = rows
    routes = [[w%4 for w in range(16)],[w//4 for w in range(16)],[0]*16]
    return dict(images=image_counts(audit),cases=examples,
                acquisitions=[acquisition(route,audit) for route in routes])


def build(audit):
    parent = source("permission-origin")["groups"]
    groups = []
    with TemporaryDirectory() as f, TemporaryDirectory() as g, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(f,"active_paired_reference.cpp" if audit else "active_paired.cpp")
        reader = compile_walk(g,"permission_audit.cpp")
        for i,n in enumerate((5,8)):
            for arm,name in enumerate(RULES,29):
                jobs = [(binary,reader,audit,n,arm,seed,PAIRS,None) for seed in SEEDS]
                runs = list(pool.map(experiment,jobs))
                comparisons = {}
                for old in parent[4*i:4*i+4]:
                    buckets = [[],[],[],[]]
                    for a,b in zip(runs,old["runs"],strict=True):
                        check_replay(a["seed"],b["seed"],"same seed")
                        flags = [all(e["idle"] for e in r["epochs"]) for r in (a,b)]
                        buckets[flags[0]+2*flags[1]].append(a["seed"])
                    comparisons[old["rule"]] = buckets
                groups.append(dict(size=n,rule=name,runs=runs,comparisons=comparisons))
    return dict(protocol(STUDY),groups=groups,theory=theory(audit))


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"window destinations")
    return 6*len(SEEDS)*2*PAIRS*32

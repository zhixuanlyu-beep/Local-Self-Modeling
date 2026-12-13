"""Recheck offline discoveries from blank, including every circuit proposal."""

from concurrent.futures import ProcessPoolExecutor
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_persistence import compile_walk
from .erosion_address_trap import EDITS, change, check_replay, protocol, reference, scalar, score, variant, feedback
from .erosion_permission_bound import source


def certify(moves,address,audit):
    measure,learn = (scalar,reference) if audit else (score,feedback)
    p = ([[0,0,0] for _ in range(5)],[0]*4) if audit else (((0,0,0),)*5,(0,)*4)
    edit = change if audit else variant
    events = []
    table = old = 0
    for move in moves:
        check_replay(move in EDITS,True,"circuit-only path")
        p = edit(*p,move)
        value = measure(p)
        veto,table = learn(table,old,value)
        check_replay(veto,None,"no cross-write on entrance")
        events.append([move,value,table])
        old = value
    check_replay(old<65535,True,"nonperfect endpoint")
    neighbors = []
    for k in EDITS:
        value = measure(edit(*p,k))
        j,_ = learn(table,old,value)
        check_replay(j,address,"uniform contradiction")
        neighbors.append(value)
    return dict(events=events,neighbors=neighbors,program=sum(map(list,p[0]),[])+list(p[1]))


def search(job):
    binary,address,seed,extended,audit = job
    args = [binary,str(address),str(seed)]
    if extended:
        args.append("extended")
    it,best,count,*tail = map(int,check_output(args).split())
    row = dict(seed=seed,iterations=it,best=best,qualifying=count)
    if extended:
        row["program"],tail = tail[:19],tail[19:]
    if tail:
        witness = certify(tail,address,audit)
        if extended:
            check_replay(witness["program"],row["program"],"recorded endpoint")
        row["witness"] = witness
    return row


def reclassify(groups):
    # Keep the old archive intact. Only use a witness if the missing row
    # can never bind itself and its slot is not prefilled.
    found = {g["address"] for g in groups if any("witness" in r for r in g["runs"])}
    decisions = []
    for mask,rows in enumerate(source("route-transfer")["matrix"]):
        for route,status in enumerate(rows):
            if status!="unknown":
                continue
            missing = [j for j in range(4) if not mask&(1<<j) and (route>>(2*j))&3!=j]
            check_replay(len(missing),1,"unique cross-write exception")
            j = missing[0]
            check_replay((route>>4)&3,j,"row 2 previously interfered")
            decisions.append([mask,route,j if j in found else None])
    return decisions


def build(study,audit):
    extended = study=="route-directed-extended"
    seeds = range(32,96) if extended else range(32)
    groups = []
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder,"route_directed_reference.cpp" if audit else "route_directed.cpp")
        for j in (0,3):
            jobs = [(binary,j,s,extended,audit) for s in seeds]
            groups.append(dict(address=j,runs=list(pool.map(search,jobs))))
    report = dict(protocol(study),groups=groups)
    if extended:
        report["reclassified"] = reclassify(groups)
    return report


def evidence(study):
    return build(study,False)


def verify(report,study):
    check_replay(report,build(study,True),"directed search and certificates")
    return sum(len(g["runs"]) for g in report["groups"])

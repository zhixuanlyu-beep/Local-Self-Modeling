"""Local route-bit changes conditioned on source and destination occupancy."""

from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from subprocess import check_output
from tempfile import TemporaryDirectory

from .erosion_permission_bound import path, uniform
from .permission_origin import PAIRS, SEEDS, bindings, check_replay, compile_walk, protocol, replay, simulate
from .validation import canonical_json

STUDY = "mutable-permission"
ARMS = ("free","source-empty","destination-empty","source-empty-destination-full",
        "fixed-zero","fixed-identity")


def execute(job):
    binary,reader,audit,n,arm,seed,limit = job
    data = bytearray()
    run = (replay if audit else simulate)((binary,n,arm,seed,limit),stream=data)
    lines = check_output([reader,str(n),str(arm),str(seed),str(limit)],input=data).splitlines()
    for epoch,line in zip(run["epochs"],lines,strict=True):
        values = list(map(int,line.split()))
        check_replay(len(values),45,"route summary")
        attempts,changes,first,identity,route = values[-5:]
        bound = bindings(values[8:16])
        usable = [j for j in range(4) if bound[j] or (route>>(2*j))&3==j]
        epoch.update(eligible=values[:4],eroded=values[4:8],bindings=bound,
                     attempts=attempts,changes=changes,first_identity=first or None,
                     identity_pairs=identity,route=route,usable=usable)
        check_replay(sum(epoch["eroded"]),epoch["clears"],"all erosions")
    return run


def targets(j,code,occupied,dest):
    # For a repeated contradiction at j, only its row and slot occupancy matter.
    if occupied>>dest&1==0:
        yield occupied|(1<<dest),dest
    index = 2*((occupied>>j)&1)+((occupied>>dest)&1)
    if code>>index&1:
        yield occupied,dest^1
        yield occupied,dest^2


def distances(j,code,audit):
    states = [(x,y) for x in range(16) for y in range(4)]
    if audit:
        # Independent forward relaxation, including redundant self-writes.
        costs = {(x,y):0 for x,y in states if x&(1<<j)}
        while True:
            prev = costs.copy()
            for x,y in states:
                if (x,y) in prev:
                    continue
                options = [(x|1<<y,y)]
                if code & (2 if x&(1<<y) else 1):
                    options.extend((x,k) for k in range(4) if (y^k).bit_count()==1)
                if any(step in prev for step in options):
                    costs[x,y] = 1+min(prev[v] for v in options if v in prev)
            if prev==costs:
                break
    else:
        incoming = {v:[] for v in states}
        for s in states:
            for t in targets(j,code,*s):
                incoming[t].append(s)
        costs = {(x,y):0 for x,y in states if x>>j&1}
        queue = deque(costs)
        while queue:
            s = queue.popleft()
            for v in incoming[s]:
                if v not in costs:
                    costs[v] = costs[s]+1
                    queue.append(v)
    return [costs.get(v) for v in states]


def theory(audit):
    p,entry = path([0,18,0])
    blocked = uniform(p,entry[-1][4],2)
    rows = []
    for code in range(16):
        graph = [distances(j,code,audit) for j in range(4)]
        counts = Counter(v for row in graph for v in row)
        check_replay(counts[None]==0,bool(code&2),"arbitrary starting routes")
        # One further proposal writes slot zero while the broken row still points there.
        check_replay(graph[2][4] is None,not bool(code&2),"blank trap after first write")
        rows.append(dict(code=code,histogram=[counts[d] for d in range(6)],
                         unreachable=counts[None],worst=max(d for d in counts if d is not None),
                         sha256=sha256(canonical_json(graph)).hexdigest()))
    return dict(entry=entry,blocked=blocked,predicates=rows)


def build(audit):
    groups = []
    with TemporaryDirectory() as f, TemporaryDirectory() as g, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(f,"active_paired_reference.cpp" if audit else "active_paired.cpp")
        reader = compile_walk(g,"permission_audit.cpp")
        for n in (5,8):
            for arm,name in enumerate(ARMS,32):
                jobs = [(binary,reader,audit,n,arm,seed,PAIRS) for seed in SEEDS]
                groups.append(dict(size=n,rule=name,runs=list(pool.map(execute,jobs))))
    return dict(protocol(STUDY),groups=groups,theory=theory(audit))


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"mutable permission formation")
    return len(ARMS)*2*len(SEEDS)*2*PAIRS*32

"""Count equivalent forecast behaviors by induction and audit the cold lock."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory

from .active_cell_paired_reference import compile_walk, replay
from .active_cells_reference import change
from .active_cell_components_reference import receipt_mask
from .evidence import EvidenceError, check_replay
from .joint_emergence import protocol


def classify(code):
    states = {(True,True,True,True,True):1}
    for _ in range(16):
        updated = Counter()
        for (z,leading,exact,prefix,subset), multiplicity in states.items():
            for ok in (False,True):
                prediction = bool(code & (1<<(2*z+ok)))
                run = leading and ok
                key = (prediction,run,exact and prediction==ok,prefix and prediction==run,
                       subset and (ok or not prediction))
                updated[key] += multiplicity
        states = updated
    totals = [sum(v for k,v in states.items() if k[i]) for i in (2,3,4)]
    return dict(code=code, exact=totals[0], prefix=totals[1], subset=totals[2])


def witness():
    state = [[0,0,0] for _ in range(5)], [0]*4
    active = [False]*4
    path = []
    for move in (108,36,17):
        before = receipt_mask(*state)
        state = change(*state,move)
        after = receipt_mask(*state)
        data = [[] for _ in active]
        expected = True
        for t in range(16):
            j = 2*expected+(before>>t&1)
            expected = active[j]
            actual = bool(after & (1<<t))
            if expected and not actual:
                raise EvidenceError("locked route vetoed")
            data[j].append(actual)
        for j,values in enumerate(data):
            if values and all(values):
                active[j]=True
        path.append([move,after,sum(2**i for i,v in enumerate(active) if v)])
    neighbors = [receipt_mask(*change(*state,m)) for m in range(116)]
    if not all(active[2:]) or 65535 in neighbors or after==65535:
        raise EvidenceError("invalid locked neighborhood")
    return dict(path=path, neighbors=neighbors)


def verify(report):
    groups = report["groups"]
    check_replay(len(groups),8,"all capacities")
    check_replay(report, dict(protocol("active-cell-forecast"), groups=groups, locked=witness(),
                              census=[classify(i) for i in range(16)]), "forecast controls")
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder,"active_paired_reference.cpp")
        for index, group in enumerate(groups):
            n = 5 if index<4 else 8
            name = ("unit","medium","long","locked")[index%4]
            jobs = [(binary,n,5+index%4,seed,131072) for seed in range(32)]
            check_replay(group,dict(size=n,rule=name,runs=list(pool.map(replay,jobs))),name)
    return 8*32*2*131072*32

"""Learn which paired tasks to protect from visited predictor addresses."""

from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory

from .active_cell_paired import compile_walk, simulate
from .active_cells import acquire, deploy, variant
from .joint_emergence import protocol


def scan(code, old):
    state = 1
    mask = 0
    visits = [0]*4
    for t in range(16):
        j = 2*state + (old>>t&1)
        visits[j] |= 1<<t
        state = code>>j&1
        mask |= state<<t
    return mask, visits


def locked(code, old, new):
    mask, visits = scan(code, old)
    if mask & ~new:
        return None
    return code | sum(1<<j for j,v in enumerate(visits) if v and not v & ~new)


def outcomes(state):
    ready, frozen, _ = acquire(*state)
    return ready & deploy(state[0], state[1][3], frozen)


def census():
    records = []
    for code in range(16):
        exact = prefix = subset = 0
        for old in range(65536):
            mask, _ = scan(code, old)
            exact += mask==old
            prefix += mask==old & ~(old+1)
            subset += not mask & ~old
        records.append(dict(code=code, exact=exact, prefix=prefix, subset=subset))
    return records


def obstruction():
    state = ((0,0,0),)*5, (0,)*4
    code = 0
    path = []
    for move in (108,36,17):
        old = outcomes(state)
        state = variant(*state,move)
        new = outcomes(state)
        code = locked(code,old,new)
        path.append([move,new,code])
    return dict(path=path, neighbors=[outcomes(variant(*state,i)) for i in range(116)])


def evidence():
    groups = []
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder,"active_paired.cpp")
        for size in (5,8):
            for arm,name in enumerate(("unit","medium","long","locked"),5):
                jobs = [(binary,size,arm,seed,131072) for seed in range(32)]
                groups.append(dict(size=size, rule=name, runs=list(pool.map(simulate,jobs))))
    return dict(protocol("active-cell-forecast"), groups=groups, census=census(), locked=obstruction())

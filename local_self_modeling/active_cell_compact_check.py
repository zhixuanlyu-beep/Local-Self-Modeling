"""Paired follow-up on disjoint streams after selecting the compact variants."""

from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory

from .active_cell_paired import compile_walk, simulate
from .active_cell_paired_reference import replay
from .evidence import check_replay
from .joint_emergence import protocol


def summarize(groups):
    outcomes = []
    for offset in (0,3):
        hits = [{r["seed"] for r in g["runs"] if all(e["idle"] for e in r["epochs"])}
                for g in groups[offset:offset+3]]
        large = hits[0]
        for compact in hits[1:]:
            outcomes.append([sorted(set(range(256,320))-large-compact),
                             sorted(compact-large),sorted(large-compact),sorted(large&compact)])
    return outcomes


def evidence():
    groups = []
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder,"active_paired.cpp")
        for n in (5,8):
            for policy,name in ((7,"long"),(11,"bit-sticky"),(12,"three-fast")):
                jobs = [(binary,n,policy,s,131072) for s in range(256,320)]
                groups.append(dict(size=n,rule=name,runs=list(pool.map(simulate,jobs))))
    return dict(protocol("active-cell-compact-check"),groups=groups,paired=summarize(groups))


def verify(report):
    groups = report["groups"]
    check_replay(len(groups),6,"matched cohorts")
    paired = []
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder,"active_paired_reference.cpp")
        for i,g in enumerate(groups):
            size = 5 if i<3 else 8
            arm = (7,11,12)[i%3]
            name = ("long","bit-sticky","three-fast")[i%3]
            runs = list(pool.map(replay,[(binary,size,arm,s,131072) for s in range(256,320)]))
            check_replay(g,dict(size=size,rule=name,runs=runs),name)
            flags = [int(None not in [e["idle"] for e in r["epochs"]]) for r in runs]
            if i%3==0:
                baseline = flags
            else:
                buckets = [[],[],[],[]]
                for j,(big,small) in enumerate(zip(baseline,flags,strict=True)):
                    buckets[2*big+small].append(256+j)
                paired.append(buckets)
    check_replay(report,dict(protocol("active-cell-compact-check"),groups=groups,paired=paired),"paired")
    return 6*64*2*4194304

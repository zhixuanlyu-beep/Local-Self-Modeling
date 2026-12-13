"""Equalize strengths without modifying subsequent counter dynamics."""

from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory

from .active_cell_forecast_control import compile_walk, divergence, simulate, replay
from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def first_split(before, after):
    # Check the seven common event fields by byte lane up to the first
    # difference in keep decisions, independently of the record parser.
    split = next((i for i,(a,b) in enumerate(zip(before[5::18],after[5::18],strict=True),1)
                  if a!=b), None)
    end = 18*split if split else len(before)
    for j in (0,1,2,3,4,6,7):
        check_replay(before[j:end:18],after[j:end:18],"pre-decision event")
    return split


def run(job):
    binary, parent, carry, audit = job
    n, seed = carry["size"],carry["seed"]
    engine = replay if audit else simulate
    results = []
    original = bytearray()
    for setting in range(9):
        data = original if setting==0 else bytearray()
        reset = 64 if setting==1 else 0
        args = binary,n,7,seed,131072,reset,0,max(0,setting-1)
        before, after = engine(args,stream=data)["epochs"]
        check_replay(before,parent["epochs"][0],"initial state")
        if setting<2:
            check_replay(after,carry["resets"][4*setting],"parent continuation")
        if audit:
            split = first_split(original,data)
        else:
            diff = divergence(original,data)
            split = diff["pair"] if diff else None
        results.append(dict(split=split,epoch=after))
    return dict(size=n, seed=seed, strengths=before["strengths"], conditions=results)


def build(audit):
    groups = read_validation(ROOT/"results/active-cell-forecast.json.gz")["groups"]
    rows = read_validation(ROOT/"results/active-cell-forecast-carry.json.gz")["rows"]
    parents = {(g["size"],r["seed"]):r for g in groups if g["rule"]=="long"
               for r in g["runs"] if r["epochs"][0]["idle"]}
    check_replay([(r["size"],r["seed"]) for r in rows],list(parents),"matched cohort")
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder,"active_paired_reference.cpp" if audit else "active_paired.cpp")
        jobs = [(binary,parents[r["size"],r["seed"]],r,audit) for r in rows]
        return dict(protocol("active-cell-forecast-scale"), rows=list(pool.map(run,jobs)))


def evidence():
    return build(False)


def verify(report):
    check_replay(len(report["rows"]),11,"all circuits")
    check_replay(report,build(True),"scale controls")
    return 11*9*2*4194304

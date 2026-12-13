"""Counterfactual interventions at the first disagreement and at deployment inversion."""

from concurrent.futures import ProcessPoolExecutor
from struct import unpack_from
from tempfile import TemporaryDirectory

from .active_cell_paired import compile_walk, simulate
from .active_cell_paired_reference import replay
from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def intervene(job):
    binary,n,parent,split,audit = job
    seed = parent["seed"]
    run = replay if audit else simulate
    original = bytearray()
    args = binary,n,7,seed,131072
    endpoints = []
    for mask in range(8):
        flags = mask%4 + 64*(mask//4)
        row = run((*args,flags),stream=original if not mask else None)
        check_replay(row["epochs"][0],parent["epochs"][0],"pre-drift match")
        if mask==0:
            check_replay(row,parent,"unchanged")
        endpoints.append(row["epochs"][1])
    clamped = None
    if split:
        trace = bytearray()
        pair = split["pair"]
        clamped = run((*args,0,pair),stream=trace)["epochs"]
        start = 18*(pair-1)
        old,trial,move,keep = unpack_from("<HHBB",original,start)
        prediction, = unpack_from("<H",original,start+16)
        check_replay([old,trial,move,keep,prediction],
                     [split["old"],split["trial"],split["edit"],split["kept"][1],
                      split["predictions"][1]],"cold event")
        check_replay(int(bool(old & ~trial)),keep,"opposite of full protection")
        check_replay(trace[start+5],split["kept"][0],"intervened decision")
        original[start+5] ^= 1
        check_replay(trace[:start+18],original[:start+18],"single changed field")
    return dict(size=n,seed=seed,resets=endpoints,clamp=clamped)


def build(audit):
    groups = read_validation(ROOT/"results/active-cell-forecast.json.gz")["groups"]
    controls = read_validation(ROOT/"results/active-cell-forecast-control.json.gz")["rows"]
    splits = {(r["size"],r["seed"]):r["cold_split"] for r in controls}
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder,"active_paired_reference.cpp" if audit else "active_paired.cpp")
        jobs = [(binary,g["size"],r,splits[g["size"],r["seed"]],audit)
                for g in groups if g["rule"]=="long"
                for r in g["runs"] if r["epochs"][0]["idle"]]
        return dict(protocol("active-cell-forecast-carry"), rows=list(pool.map(intervene,jobs)))


def evidence():
    return build(False)


def verify(report):
    check_replay([(r["size"],r["seed"]) for r in report["rows"]],
                 [(5,12),(5,21)]+[(8,s) for s in (5,6,7,8,20,24,26,27,30)],"all initial hits")
    check_replay(report, build(True), "forecast carry")
    return sum(8+int(r["clamp"] is not None) for r in report["rows"])*2*4194304

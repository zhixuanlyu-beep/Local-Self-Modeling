"""Independent component resets with identical future randomness."""

from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory

from .active_cell_carry import parents
from .active_cell_paired import compile_walk, simulate
from .active_cell_paired_reference import replay
from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def cohort():
    rows = read_validation(ROOT/"results/active-cell-carry.json.gz")["rows"]
    check_replay(len(rows), 9, "selected starts")
    return rows


def evidence():
    rows = []
    rules = ["open","hard","leaky","empty-table","empty-wide"]
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder, "active_paired.cpp")
        for row in cohort():
            arm = rules.index(row["rule"])
            jobs = [(binary,8,arm,row["seed"],131072,4*i) for i in range(16)]
            results = [r["epochs"][1] for r in pool.map(simulate,jobs)]
            kept = [15-i for i,r in enumerate(results) if r["idle"]]
            minimal = sorted(x for x in kept if not any(y!=x and y&x==y for y in kept))
            rows.append(dict(rule=row["rule"], seed=row["seed"], minimal=minimal, resets=results))
    return dict(protocol("active-cell-factors"), rows=rows)


def verify(report):
    expected = []
    paired = parents("paired")
    release = parents("release")
    for arm, group in ((1,paired[4]), (2,paired[5]), (4,release[3])):
        for parent in group["runs"]:
            before = parent["epochs"][0]
            if before["idle"]:
                expected.append((group["rule"],parent["seed"],arm,before))
    check_replay(len(report["rows"]), len(expected), "complete factorial")
    check_replay(report, dict(protocol("active-cell-factors"), rows=report["rows"]), "protocol")
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder, "active_paired_reference.cpp")
        for (rule, seed, arm, before), base, row in zip(expected,cohort(),report["rows"],strict=True):
            jobs = [(binary,8,arm,seed,131072,mask<<2) for mask in range(16)]
            outcomes = []
            for run in pool.map(replay,jobs):
                check_replay(run["epochs"][0], before, "unchanged prefix")
                outcomes.append(run["epochs"][1])
            check_replay(outcomes[0], base["resets"][0], "retain all")
            check_replay(outcomes[15], base["resets"][2], "retain circuit only")
            minimal = []
            for retained in range(16):
                if outcomes[retained^15]["idle"] and all(retained&m!=m for m in minimal):
                    minimal.append(retained)
            check_replay(row, dict(rule=rule, seed=seed, minimal=minimal, resets=outcomes), "fields")
    return len(expected)*16*2*4194304

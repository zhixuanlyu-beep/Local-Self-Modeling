"""Post-selection factorial intervention, keeping every future proposal aligned."""

from tempfile import TemporaryDirectory

from .active_cell_paired import compile_walk, simulate
from .active_cell_paired_reference import replay
from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def parents(name):
    return read_validation(ROOT/f"results/active-cell-{name}.json.gz")["groups"]


def evidence():
    rows = []
    with TemporaryDirectory() as folder:
        binary = compile_walk(folder, "active_paired.cpp")
        for name, offset, count in (("paired",0,3), ("release",3,2)):
            for i, group in enumerate(parents(name)):
                for parent in group["runs"]:
                    if parent["epochs"][0]["idle"] is None:
                        continue
                    n, seed = group["size"], parent["seed"]
                    arms = []
                    for reset in range(4):
                        job = binary,n,offset+i%count,seed,131072,reset
                        before, after = simulate(job)["epochs"]
                        check_replay(before, parent["epochs"][0], "same prefix")
                        if reset==0:
                            check_replay(after, parent["epochs"][1], "original continuation")
                        arms.append(after)
                    rows.append(dict(size=n, rule=group["rule"], seed=seed, resets=arms))
    return dict(protocol("active-cell-carry"), rows=rows)


def verify(report):
    check_replay(len(report["rows"]), 9, "all interventions")
    sources = parents("paired")+parents("release")
    selected = [(group["rule"], row["seed"]) for group in sources for row in group["runs"]
                if row["epochs"][0]["idle"] is not None]
    registry = [("hard",1,[13,16,23,31]), ("leaky",2,[20,23]), ("empty-wide",4,[1,17,19])]
    check_replay(selected, [(rule,s) for rule,_,seeds in registry for s in seeds], "cohort")
    rows = []
    with TemporaryDirectory() as folder:
        binary = compile_walk(folder, "active_paired_reference.cpp")
        for rule, policy, seeds in registry:
            group, = [g for g in sources if g["size"]==8 and g["rule"]==rule]
            for seed in seeds:
                original = group["runs"][seed]["epochs"]
                endpoints = []
                for reset in (0,1,2,3):
                    first, last = replay((binary,8,policy,seed,131072,reset))["epochs"]
                    check_replay(first, original[0], "pre-intervention history")
                    if not reset:
                        check_replay(last, original[1], "parent match")
                    endpoints.append(last)
                rows.append(dict(size=8, rule=rule, seed=seed, resets=endpoints))
    check_replay(report, dict(protocol("active-cell-carry"), rows=rows), "carry")
    return len(rows)*4*2*4194304

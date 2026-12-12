"""Intervene on the pre-goal signal selecting protected successes."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from struct import unpack
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_persistence import compile_walk
from .active_cells import annotate, measure
from .joint_emergence import protocol

RULES = ("internal", "low", "internal-bypass", "high-bypass", "total")


def run_seed(job):
    program, n, mode, seed, budget = job
    raw = check_output([program, str(n), str(mode), str(seed), str(budget)])
    probes, missed, kept, bypassed, partial, high, low = unpack("<7I", raw[-28:])
    end = len(raw)-32-3*n
    trace = raw[:end]
    steps = len(trace)//5
    cells = [list(raw[i:i+3]) for i in range(end, end+3*n, 3)]
    outputs = list(raw[-32:-28])
    score = measure(cells, outputs)
    return dict(seed=seed, steps=steps, probes=probes, deployments=16*steps-missed, timeouts=missed,
                commits=kept, bypassed=bypassed, partial=partial, high_effect=high, low_effect=low,
                sha256=sha256(trace).hexdigest(), cells=cells, outputs=outputs, score=score,
                analysis=annotate(cells, outputs) if score == 16 else None)


def evidence(sticky=False):
    rules = ("internal", "inverse", "random") if sticky else RULES
    study = "active-cell-latches" if sticky else "active-cell-protection"
    groups = []
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder, "active_protection.cpp")
        for n in (5, 8):
            for mode, name in enumerate(rules, 5 if sticky else 0):
                jobs = [(binary, n, mode, seed, 262144) for seed in range(256)]
                groups.append(dict(size=n, rule=name, runs=list(pool.map(run_seed, jobs))))
    return dict(protocol(study), groups=groups)

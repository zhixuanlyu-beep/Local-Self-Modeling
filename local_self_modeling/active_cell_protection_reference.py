"""Independently rebuild the pre-goal latches, interventions and programs."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_persistence import compile_walk
from .active_cells_reference import points, scalar
from .evidence import check_replay
from .joint_emergence import protocol


def replay(job):
    binary, n, mode, seed, limit = job
    raw = check_output([binary, str(n), str(mode), str(seed), str(limit)])
    steps, early, delivered, accepted, overrides, mixed, high, low = map(int, raw[-72:].split())
    trace = raw[:-76-3*n]
    check_replay(len(trace), steps*5, "trial count")
    end = len(trace)
    cells = [list(raw[k:k+3]) for k in range(end, len(raw)-76, 3)]
    ports = list(raw[-76:-72])
    score = points(cells, ports)
    check_replay(steps if score < 16 else limit, limit, "uncensored failure")
    check_replay(trace[-4:-2] == b'\xff\xff', score == 16, "confirmation")
    return dict(seed=seed, steps=steps, probes=32*steps-early, deployments=delivered,
                timeouts=16*steps-delivered, commits=accepted, bypassed=overrides, partial=mixed,
                high_effect=high, low_effect=low, sha256=sha256(trace).hexdigest(),
                cells=cells, outputs=ports, score=score, analysis=scalar(cells, ports) if score==16 else None)


def verify(report):
    groups = report["groups"]
    check_replay(report, dict(protocol("active-cell-protection"), groups=groups), "protection protocol")
    check_replay(len(groups), 10, "all controls")
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder, "active_protection_reference.cpp")
        for i, group in enumerate(groups):
            n, mode = (5 if i < 5 else 8), i % 5
            name = ("internal", "low", "internal-bypass", "high-bypass", "total")[mode]
            jobs = [(binary, n, mode, seed, 1 << 18) for seed in range(256)]
            expected = dict(size=n, rule=name, runs=list(pool.map(replay, jobs)))
            check_replay(group, expected, f"protection arm {i}")
    return 2560

"""Single-pulse retention and two veto controls with homogeneous active cells."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from struct import unpack
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_persistence import compile_walk
from .active_cells import annotate, measure
from .joint_emergence import protocol

STUDY = "active-cell-receipts"
RULES = ("immediate", "veto", "prefix")
LIMIT = 4194304


def run_seed(job):
    binary, n, rule, seed, limit = job
    data = check_output([binary, str(n), str(rule), str(seed), str(limit)])
    elapsed, confirmed, proposals, commits, probes, timeouts = unpack("<6I", data[-24:])
    trace = data[:-(3*n+28)]
    state = data[-(3*n+28):-24]
    cells = [list(state[i:i+3]) for i in range(0, 3*n, 3)]
    outputs = list(state[-4:])
    score = measure(cells, outputs)
    entry = None
    if score == 16:
        if rule == 0:
            entry = len(trace.rstrip(b'\xff'))
        else:
            entry = elapsed - 16
    return dict(seed=seed, tasks=elapsed, confirmed=confirmed or None, entry=entry, proposals=proposals,
                commits=commits, probes=probes, timeouts=timeouts, deployments=elapsed-timeouts,
                sha256=sha256(trace).hexdigest(), cells=cells, outputs=outputs, score=score,
                analysis=annotate(cells, outputs) if score == 16 else None)


def evidence():
    groups = []
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder, "active_receipts.cpp")
        for n in (5, 8):
            for i, rule in enumerate(RULES):
                jobs = [(binary, n, i, seed, LIMIT) for seed in range(256)]
                groups.append(dict(size=n, rule=rule, runs=list(pool.map(run_seed, jobs))))
    return dict(protocol(STUDY), groups=groups)

"""Independent response-vector reconstruction of each score-free trace."""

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
    # Text trailer follows a fixed-size final program and variable-length log.
    start = len(raw) - 54
    elapsed, confirmed, proposals, accepted, early, deliveries = map(int, raw[start:].split())
    split = start - (3*n + 4)
    trace = raw[:split]
    check_replay(split, 3 * proposals if mode else elapsed, "complete receipt history")
    cells = [list(raw[k:k+3]) for k in range(split, start-4, 3)]
    ports = list(raw[start-4:start])
    score = points(cells, ports)
    entry = None
    if score == 16:
        if mode:
            entry = elapsed-16
        else:
            entry = elapsed
            while entry and trace[entry-1] == 255:
                entry -= 1
    return dict(seed=seed, tasks=elapsed, confirmed=confirmed or None, entry=entry,
                proposals=proposals, commits=accepted, probes=2*elapsed-early, timeouts=elapsed-deliveries,
                deployments=deliveries, sha256=sha256(trace).hexdigest(), cells=cells, outputs=ports,
                score=score, analysis=scalar(cells, ports) if score == 16 else None)


def verify(report):
    check_replay(report, dict(protocol("active-cell-receipts"), groups=report["groups"]), "receipt protocol")
    check_replay(len(report["groups"]), 6, "matched receipt groups")
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder, "active_receipts_reference.cpp")
        for index, group in enumerate(report["groups"]):
            n, mode = (5, 8)[index // 3], index % 3
            jobs = [(binary, n, mode, seed, 2**22) for seed in range(256)]
            runs = list(pool.map(replay, jobs))
            expected = dict(size=n, rule=("immediate", "veto", "prefix")[mode], runs=runs)
            check_replay(group, expected, f"group {index}")
    return 1536

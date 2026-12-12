"""Recompute all proposals independently; replay each hit again in the original model."""

from base64 import b64decode, b64encode
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from random import Random
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_persistence import compile_walk, sources
from .active_cells import measure, variant
from .active_cells_reference import points, scalar
from .evidence import EvidenceError, check_replay
from .joint_emergence import protocol


def replay_winner(size, history):
    cells = ((0, 0, 0),) * size
    ports = (0, 0, 0, 0)
    best = measure(cells, ports)
    for move, stored in zip(history[::2], history[1::2]):
        proposed, outputs = variant(cells, ports, move)
        score = measure(proposed, outputs)
        if best == 16 or score != stored:
            raise EvidenceError("original Python proposal replay failed")
        if score >= best:
            cells, ports, best = proposed, outputs, score
    return list(map(list, cells)), list(ports)


def audit_run(job):
    binary, n, seed, prefix, row = job
    rng = Random(seed)
    moves = bytes(rng.randrange(2*n*n + 14*n - 4) for _ in range(262144))
    result = check_output([binary], input=bytes([n]) + moves)
    steps = len(result) - (3*n + 4)
    scores = result[:steps]
    hit = 16 in scores
    if (scores.find(16) + 1 if hit else 262144) != steps:
        raise EvidenceError("invalid reference stopping time")
    cells = [list(result[i:i+3]) for i in range(steps, steps+3*n, 3)]
    outputs = list(result[-4:])
    if points(cells, outputs) != max(scores):
        raise EvidenceError("retained active program disagrees with receipts")
    trace = bytearray()
    first = {}
    for i, value in enumerate(scores):
        trace.extend((moves[i], value))
        first.setdefault(str(value), i+1)
    if trace[:8192] != b64decode(prefix, validate=True):
        raise EvidenceError("original trajectory prefix mismatch")
    hashes = [sha256(trace[i:i+8192]).hexdigest() for i in range(0, len(trace), 8192)]
    expected = dict(seed=seed, steps=steps, score=max(scores), cells=cells, outputs=outputs, segments=hashes,
                    first=first, history=b64encode(trace).decode() if hit else None,
                    analysis=scalar(cells, outputs) if hit else None)
    check_replay(row, expected, f"long active walk {n}/{seed}")
    if hit:
        final_cells, final_ports = replay_winner(n, trace)
        check_replay([final_cells, final_ports], [cells, outputs], "original Python winner")
    return max(scores)


def verify(report):
    check_replay(report, dict(protocol("active-cell-persistence"), groups=report["groups"]), "walk protocol")
    check_replay(len(report["groups"]), 2, "walk groups")
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder, "active_walk_reference.cpp")
        for n, group, source in zip((5, 8), report["groups"], sources()):
            check_replay(len(group["runs"]), 256, "all long walks")
            jobs = [(binary, n, i, source["runs"][i]["history"], row)
                    for i, row in enumerate(group["runs"])]
            counts = Counter(str(value) for value in pool.map(audit_run, jobs))
            check_replay(group, dict(size=n, runs=group["runs"], counts=dict(counts)), "walk outcomes")
    return 512

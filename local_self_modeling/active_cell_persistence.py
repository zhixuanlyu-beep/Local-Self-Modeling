"""Long free-wiring searches with deterministic replay codes for censored paths."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from random import Random
from subprocess import check_output, run
from tempfile import TemporaryDirectory

from .active_cells import annotate
from .evidence import check_replay
from .joint_emergence import ROOT, pack, protocol
from .validation import read_validation

STUDY = "active-cell-persistence"
CAP = 262144
BLOCK = 4096


def compile_walk(directory, name):
    binary = Path(directory) / "walk"
    run(["c++", "-O3", "-std=c++17", str(Path(__file__).with_name(name)), "-o", str(binary)], check=True)
    return binary


def search(job):
    binary, size, seed, prefix = job
    degree = size * (2 * (size + 3) + 4) + 4 * (size - 1)
    rng = Random(seed)
    moves = bytes(rng.randrange(degree) for _ in range(CAP))
    data = check_output([binary], input=bytes([size]) + moves)
    scores, state = data[:-(3*size+4)], data[-(3*size+4):]
    cells = [list(state[i:i+3]) for i in range(0, 3*size, 3)]
    ports = list(state[-4:])
    history = bytearray(2 * len(scores))
    history[::2], history[1::2] = moves[:len(scores)], scores
    check_replay(pack(history[:2*BLOCK]), prefix, "registered 4096-proposal prefix")
    segments = [sha256(history[i:i+2*BLOCK]).hexdigest() for i in range(0, len(history), 2*BLOCK)]
    winner = scores[-1] == 16
    return dict(seed=seed, steps=len(scores), score=max(scores), cells=cells, outputs=ports,
                segments=segments, history=pack(history) if winner else None,
                first={str(s): scores.index(s)+1 for s in sorted(set(scores))},
                analysis=annotate(cells, ports) if winner else None)


def sources():
    five = read_validation(ROOT / "results/active-cell-five-search.json.gz")["group"]
    eight = read_validation(ROOT / "results/active-cells.json.gz")["groups"][2]
    return five, eight


def evidence():
    report = protocol(STUDY)
    report["groups"] = []
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder, "active_walk.cpp")
        for group in sources():
            size = group["size"]
            jobs = [(binary, size, r["seed"], r["history"]) for r in group["runs"]]
            rows = list(pool.map(search, jobs))
            report["groups"].append(dict(size=size, runs=rows,
                                         counts=dict(Counter(str(r["score"]) for r in rows))))
    return report

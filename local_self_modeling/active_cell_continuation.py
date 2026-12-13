"""Separate first perfection from sustained performance under continued edits."""

from hashlib import sha256
from struct import iter_unpack, unpack
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_persistence import compile_walk
from .active_cell_second_tick import choose, prefix
from .active_cell_width import encode, pulse, variant
from .evidence import EvidenceError
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def winners():
    groups = read_validation(ROOT / "results/active-cell-receipts.json.gz")["groups"]
    for group in groups:
        for row in group["runs"]:
            if row["score"] == 16:
                yield group["rule"], row


def escape(row):
    cells = tuple(map(tuple, row["cells"])) + ((0, 0, 0),)*(11-len(row["cells"]))
    ports = tuple(row["outputs"])
    state = cells, ports
    edits = []
    for item in prefix(cells, ports, choose(cells, ports)):
        for move in encode(state, item):
            state = variant(*state, move)
            edits.append(move)
            if pulse(state)[2] != 65535:
                raise EvidenceError("premature loss")
    if pulse(state)[1]:
        raise EvidenceError("selection not silent")
    for move in encode(state, (ports[2], 2, 0)):
        state = variant(*state, move)
        edits.append(move)
        if pulse(state)[2] != 65535:
            return edits
    raise EvidenceError("no departure")


def monitor(binary, row, index, veto):
    n = len(row["cells"])
    data = bytes(sum(row["cells"], [])+row["outputs"])
    raw = check_output([binary, str(n), str(index), str(int(veto))], input=data)
    perfect, permitted = unpack("<HH", raw[:4])
    trace = raw[4:4+4096*7]
    commits, = unpack("<H", raw[4+len(trace):6+len(trace)])
    end = raw[6+len(trace):]
    losses, recoveries = [], []
    intact = True
    good = 0
    for t, (_, _, _, retained) in enumerate(iter_unpack("<BHHH", trace), 1):
        after = retained == 65535
        good += after
        if intact != after:
            (losses if intact else recoveries).append(t)
        intact = after
    return dict(perfect_neighbors=perfect, permitted_losses=permitted, commits=commits,
                losses=len(losses), recoveries=len(recoveries), perfect_steps=good,
                first_loss=next(iter(losses), None), first_recovery=next(iter(recoveries), None),
                sha256=sha256(trace).hexdigest(), cells=[list(end[k:k+3]) for k in range(0, 3*n, 3)],
                outputs=list(end[-4:]))


def evidence():
    with TemporaryDirectory() as folder:
        binary = compile_walk(folder, "active_continuation.cpp")
        rows = [dict(source=rule, size=len(row["cells"]), seed=row["seed"], escape=escape(row),
                     overwrite=monitor(binary, row, i, False), veto=monitor(binary, row, i, True))
                for i, (rule, row) in enumerate(winners())]
    return dict(protocol("active-cell-continuation"), rows=rows)

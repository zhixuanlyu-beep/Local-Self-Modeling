"""Matched interventions and unseen query sequences on the full winner population."""

from hashlib import sha256

from .active_cells import FIRST, SECOND, acquire, deploy, measure
from .joint_emergence import ROOT, protocol
from .undifferentiated_cells import ACTUATOR, FULL, GOAL, outcome, update
from .validation import read_validation

STUDY = "active-cell-organization"


def minimal(masks):
    found = []
    for mask in masks:
        if not any(mask & prior == prior for prior in found):
            found.append(mask)
    return found


def analyze(row):
    cells, outputs = row["cells"], row["outputs"]
    _, state, _ = acquire(cells, outputs)
    codes = [[i for i, value in enumerate(state) if value in (label, FULL ^ label)]
             for label in (FIRST, SECOND, FIRST ^ SECOND)]
    masks = range(1, 1 << len(cells))
    separating = []
    for mask in masks:
        signatures = {tuple(word >> case & 1 for i, word in enumerate(state) if mask >> i & 1)
                      for case in (0, 4, 8, 12)}
        if len(signatures) == 4:
            separating.append(mask)
    tests = []
    for shift, target in ((8, ACTUATOR), (4, FULL ^ ACTUATOR)):
        donor = [sum((word >> (case ^ shift) & 1) << case for case in range(16)) for word in state]
        receipts = []
        for mask in masks:
            modified = tuple(donor[i] if mask >> i & 1 else word for i, word in enumerate(state))
            receipts.append(deploy(cells, outputs[3], modified))
        tests.append(dict(receipts=receipts, minimal=minimal(m for m in masks if receipts[m-1] == target)))
    deletion = []
    for i in range(len(cells)):
        edited = cells.copy()
        edited[i] = [0, 0, 0]
        deletion.append(None if i in outputs else measure(edited, outputs))
    parity = []
    for start in (0, FULL):
        once = update(cells, state, 0, start, 0)
        twice = update(cells, once, 0, FULL ^ start, 0)
        route = update(cells, twice, 0, 0, GOAL)[outputs[3]]
        parity.append(outcome(route, FIRST ^ SECOND).bit_count() // 2)
    return dict(seed=row["seed"], codes=codes, separating=minimal(separating), swaps=tests,
                deletion=deletion, parity=parity)


def evidence():
    path = ROOT / "results" / "active-cell-persistence.json.gz"
    source = read_validation(path)
    rows = [[analyze(row) for row in group["runs"] if row["score"] == 16] for group in source["groups"]]
    return dict(protocol(STUDY), source_sha256=sha256(path.read_bytes()).hexdigest(), groups=rows)

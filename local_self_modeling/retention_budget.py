"""Evolution of retention gates under a bounded success-dependent resource supply."""

from hashlib import sha256
from random import Random

from .joint_emergence import ROOT, pack, protocol
from .joint_emergence_reference import unpack
from .receipt_retention import TASKS, receipt
from .validation import read_validation

N = 262144
STUDY = "retention-budget"


def survives(success, refill):
    reserve = 16
    seen = set()
    while reserve not in seen:
        seen.add(reserve)
        for i in range(16):
            reserve = min(16, reserve - 1 + refill * ((success >> i) & 1))
            if not reserve:
                return False
    return True


def census(success, silent, refill):
    sustainable = {pattern for pattern in set(success) if survives(pattern, refill)}
    stable = bytearray(8 * N)
    rows = []
    for gate in range(8):
        good = bad = 0
        first = None
        for i, ok in enumerate(success):
            if ok not in sustainable:
                continue
            if ok and not gate & 1 or ok + silent[i] != 65535 and not gate & 2 or silent[i] and not gate & 4:
                continue
            stable[gate * N + i] = 1
            if ok == 65535:
                good += 1
            else:
                bad += 1
                if first is None:
                    first = gate * N + i
        rows.append(dict(gate=gate, good=good, bad=bad, first_bad=first))
    return dict(mask=pack(stable), gates=rows)


def run(seed, success, silent):
    random = Random(seed)
    word, reserve = 0, 16
    epochs = []
    for drift in range(2):
        events = bytearray()
        last = 0
        for t in range(32768):
            response = receipt(word % N, TASKS[t % 16])
            kind = 2 if response is None else int(response == bool(drift))
            reserve -= int(kind != 0)
            allowed = word >> (18 + kind) & 1
            if not allowed or not reserve:
                bit = random.randrange(21)
                events.append(bit + 21 * (not reserve))
                word ^= 1 << bit
                reserve = 16
                last = t + 1
            else:
                events.append(42)
        program = word % N
        stable = word & N and not silent[program] and success[program] == (0 if drift else 65535)
        epochs.append(dict(events=pack(events), word=word, reserve=reserve, entry=last if stable else None))
    return dict(seed=seed, epochs=epochs)


def evidence():
    path = ROOT / "results" / "receipt-retention.json.gz"
    source = read_validation(path)
    masks = [unpack(source[key], N, ranks=True) for key in ("success", "silence")]
    return dict(protocol(STUDY), source_sha256=sha256(path.read_bytes()).hexdigest(),
                budgets=[census(*masks, r) for r in range(3)], runs=[run(seed, *masks) for seed in range(32)])

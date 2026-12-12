"""Check periodic survival by total resource balance and replay pulse histories."""

from base64 import b64encode
from hashlib import sha256
from random import Random

from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .joint_emergence_reference import unpack
from .validation import read_validation


def classify(ok, missing, rate):
    flags = bytearray()
    groups = []
    for gate in range(8):
        successes = failures = 0
        first = None
        for index, passed in enumerate(ok):
            blocked = ((0 if gate & 1 else passed) | (0 if gate & 4 else missing[index]) |
                       (0 if gate & 2 else (65535 ^ passed ^ missing[index])))
            # With nonnegative drift, a fall from capacity loses at most
            # eight units for r=2 and zero for r=1, even across a cycle seam.
            valid = not blocked and rate * passed.bit_count() >= 16
            if valid and passed == 65535:
                successes += 1
            elif valid:
                failures += 1
                if first is None:
                    first = len(flags)
            flags.append(valid)
        groups.append(dict(gate=gate, good=successes, bad=failures, first_bad=first))
    return dict(mask=b64encode(flags).decode(), gates=groups)


def replay(seed, ok, missing):
    generator = Random(seed)
    state = spent = 0
    reports = []
    for desired in (ok, [65535 ^ a ^ b for a, b in zip(ok, missing)]):
        history = bytearray()
        entry = None
        for i in range(32768):
            gate, code = divmod(state, 262144)
            if entry is None and gate % 2 and desired[code] == 65535:
                entry = i
            marker = 2**(i % 16)
            flag = 4 if missing[code] & marker else 1 if desired[code] & marker else 2
            if flag != 1:
                spent += 1
            if spent < 16 and gate & flag:
                history.append(42)
                continue
            choice = generator.randrange(21)
            history.append(choice if spent < 16 else choice + 21)
            state ^= 2**choice
            spent = 0
        if entry is None and (state & 262144) and desired[state % 262144] == 65535:
            entry = 32768
        reports.append(dict(events=b64encode(history).decode(), word=state, reserve=16 - spent, entry=entry))
    return dict(seed=seed, epochs=reports)


def verify(report):
    path = ROOT / "results" / "receipt-retention.json.gz"
    source = read_validation(path)
    masks = [unpack(source[key], 262144, ranks=True) for key in ("success", "silence")]
    expected = dict(protocol("retention-budget"), source_sha256=sha256(path.read_bytes()).hexdigest(),
                    budgets=[classify(*masks, r) for r in range(3)],
                    runs=[replay(seed, *masks) for seed in range(32)])
    check_replay(report, expected, "resource balance and individual task replay")
    return 3 * 2097152

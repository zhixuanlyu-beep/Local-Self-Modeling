"""Verify self-modification certificates with independent local recurrences."""

from base64 import b64encode
from hashlib import sha256

from .evidence import EvidenceError, check_replay
from .joint_emergence import ROOT, protocol
from .joint_emergence_reference import unpack
from .receipt_retention_reference import verify as check_masks
from .validation import read_validation


def classify(source):
    count = 262144
    ok = unpack(source["success"], count, ranks=True)
    silent = unpack(source["silence"], count, ranks=True)
    stable = bytearray()
    rows = []
    for gate in range(8):
        start = len(stable)
        for passed, absent in zip(ok, silent):
            preserved = 0
            if gate & 1:
                preserved |= passed
            if gate & 2:
                preserved |= 65535 ^ (passed | absent)
            if gate & 4:
                preserved |= absent
            stable.append(0 if preserved != 65535 else 1 if passed == 65535 else 2)
        good = stable.count(1, start)
        bad = stable.count(2, start)
        reliable = good == ok.count(65535) and bad == 0
        if reliable:
            for idx in range(start, len(stable)):
                if stable[idx]:
                    stable[idx] = 3
        rows.append(dict(gate=gate, good=good, bad=bad, reliable=reliable))
    return stable, rows


def check_ranks(record, status, targets):
    ranks = unpack(record["ranks"], len(status))
    edits = [2**digit for digit in range(21)]
    for word, kind in enumerate(status):
        if kind:
            expected = 0 if kind in targets else 255
        else:
            best = min(ranks[word ^ mask] for mask in edits)
            expected = 255 if best == 255 else best + 1
        if ranks[word] != expected:
            raise EvidenceError(f"incorrect mutation rank at {word}")
    path = record["zero_path"]
    if ranks[0] == 255:
        check_replay(path, None, "unreachable witness")
    else:
        check_replay(len(path), 1 + ranks[0], "shortest path length")
        check_replay(path[0], 0, "blank origin")
        for i, (before, after) in enumerate(zip(path, path[1:]), 1):
            if type(after) is not int or before ^ after not in edits or ranks[after] != ranks[0] - i:
                raise EvidenceError("invalid gate or program edit")
    check_replay(record, dict(ranks=record["ranks"], zero_path=path,
                              reachable=len(status) - ranks.count(255)), "mutation certificate")


def verify(report):
    path = ROOT / "results" / "receipt-retention.json.gz"
    source = read_validation(path)
    check_masks(source)
    status, gates = classify(source)
    targets = {"successful": {1, 3}, "imperfect": {2}, "reliable": {3}}
    expected = dict(protocol("mutable-retention"), source_sha256=sha256(path.read_bytes()).hexdigest(),
                    status=b64encode(status).decode(), gates=gates,
                    regions={key: report["regions"][key] for key in targets})
    check_replay(report, expected, "mutable retention")
    for key, kinds in targets.items():
        check_ranks(report["regions"][key], status, kinds)
    return len(status)

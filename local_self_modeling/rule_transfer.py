"""All training submenus and the programs they fail to distinguish."""

from hashlib import sha256

from .joint_emergence import ROOT, protocol
from .joint_emergence_reference import unpack
from .rule_formation import BODIES, acquire
from .validation import read_validation

STUDY = "rule-transfer"
ALL = 65535


def covers(word):
    for body in BODIES:
        events, slots = acquire(word, lambda port, cmd: int(body[port] == cmd))
        if slots is None or events[0][0] == events[-1][0]:
            return False
    return True


def census(masks, restricted):
    counts = [0] * 65536
    first = [None] * 65536
    for word, mask in enumerate(masks):
        if restricted and not covers(word):
            continue
        counts[mask] += 1
        if mask != ALL and first[mask] is None:
            first[mask] = word
    # Superset zeta transform, carrying the minimum bad program in parallel.
    for index in range(16):
        bit = 1 << index
        for mask in range(65536):
            if mask & bit:
                continue
            counts[mask] += counts[mask + bit]
            other = first[mask + bit]
            if other is not None and (first[mask] is None or first[mask] > other):
                first[mask] = other
    sufficient = {m for m, n in enumerate(counts) if n and first[m] is None}
    minimal = sorted(m for m in sufficient if all(m ^ (1 << b) not in sufficient
                                                 for b in range(16) if m >> b & 1))
    return dict(counts=counts, counterexamples=first, minimal=minimal,
                tasks=min(map(int.bit_count, minimal), default=None),
                bodies=min((sum(bool(m & (15 << i)) for i in range(0, 16, 4)) for m in minimal), default=None))


def evidence():
    path = ROOT / "results" / "receipt-retention.json.gz"
    masks = unpack(read_validation(path)["success"], 262144, ranks=True)
    return dict(protocol(STUDY), source_sha256=sha256(path.read_bytes()).hexdigest(),
                unrestricted=census(masks, False), coverage=census(masks, True))

"""Verify training menus by listing submasks of each distinct behavior."""

from hashlib import sha256

from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .rule_formation_reference import evaluate, tables


def summarize(groups):
    counts = [0] * 65536
    failures = [None] * 65536
    for pattern, programs in groups.items():
        mask = pattern
        while True:
            counts[mask] += len(programs)
            if pattern < 65535 and failures[mask] is None:
                failures[mask] = programs[0]
            if mask == 0:
                break
            mask = (mask - 1) & pattern
    perfect = counts[-1]
    minimal = []
    for mask in sorted(range(65536), key=int.bit_count):
        if perfect and counts[mask] == perfect and not any(mask & prev == prev for prev in minimal):
            minimal.append(mask)
    return dict(counts=counts, counterexamples=failures, minimal=sorted(minimal),
                tasks=min((bin(mask).count("1") for mask in minimal), default=None),
                bodies=min((4 - format(mask, "04x").count("0") for mask in minimal), default=None))


def verify(report):
    unrestricted, covered = {}, {}
    for word in range(262144):
        program = tables(word)
        pattern = 0
        both = True
        for body in range(4):
            trace = []
            evaluate(program, body, trace)
            if not trace or len({event[0] for event in trace[0]["events"]}) < 2:
                both = False
            for index, event in enumerate(trace):
                pattern += event["success"] << (4 * body + index)
        unrestricted.setdefault(pattern, []).append(word)
        if both:
            covered.setdefault(pattern, []).append(word)
    path = ROOT / "results" / "receipt-retention.json.gz"
    expected = dict(protocol("rule-transfer"), source_sha256=sha256(path.read_bytes()).hexdigest(),
                    unrestricted=summarize(unrestricted), coverage=summarize(covered))
    check_replay(report, expected, "independent training subsets")
    return 131072

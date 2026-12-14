"""Exact retrospective memory and missing-event controls on frozen tank flags."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from math import prod

from .evidence import check_replay, encode_report, read_report
from .physical_evidence_audit import ROOT, inputs

REPORT = ROOT / "results/evidence-ablation.json"
PLAN_SHA = "91923d836170359e7d73cc6d64b2b9768207252d43566cf3b264262086baa0d8"
METER_SHA = "6a70e32ce240fbadc9d833da3902c9db30cbd0285ab895c308de4a14927e718a"


def trace_scores(codes, labels, transition, output):
    """Score each initial state, then every possible one-event omission.

    A missing event incurs neither a score nor a state change. Columns of
    suffix are the initial states just before reading the next retained code.
    """
    n = len(codes)
    suffix = [[0, 0] for _ in range(n + 1)]
    for i in reversed(range(n)):
        for state in (0, 1):
            j = 2 * codes[i] + state
            suffix[i][state] = (output[j] == labels[i]) + suffix[i + 1][transition[j]]
    deleted = []
    for state in (0, 1):
        prefix = 0
        row = []
        for i, code in enumerate(codes):
            row.append(prefix + suffix[i + 1][state])
            j = 2 * code + state
            prefix += output[j] == labels[i]
            state = transition[j]
        deleted.append(row)
    return suffix[0], deleted


def row_counts(codes, labels, transition, start):
    counts = [[0] * 4 for _ in transition]
    state = start
    for code, label in zip(codes, labels, strict=True):
        j = 2 * code + state
        counts[j][label] += 1
        state = transition[j]
    return counts


def reset_multiplicity(codes, labels):
    """Independent full-table count including ties and never-visited rows."""
    counts = Counter()
    for transition in product(range(2), repeat=8):
        rows = row_counts(codes, labels, transition, 0)
        score = sum(max(row) for row in rows)
        counts[score] += prod(row.count(max(row)) for row in rows)
    return max(counts), counts[max(counts)]


def optimize(codes, labels):
    """Exact optima over deterministic one-bit-state, two-bit-output machines."""
    if not codes or len(codes) != len(labels):
        raise ValueError("expected nonempty, matched sequences")
    # Labels never seen with code c score zero for c in every deletion and
    # start state. Replacing such outputs cannot hurt, since transitions are
    # independent of the output table. Keep a single dummy for absent codes.
    valid = [sorted({y for x, y in zip(codes, labels) if x == c}) or [0]
             for c in range(4)]
    choices = [row for row in valid for _ in range(2)]
    winners = {}
    best = {k: -1 for k in ("reset", "unknown", "drop", "unknown_drop")}
    for transition in product(range(2), repeat=8):
        counts = [row_counts(codes, labels, transition, s) for s in (0, 1)]
        # Dropping the last event leaves its prefix. Hence the worst score
        # with a deletion cannot exceed the complete score from that start.
        if sum(max(row) for row in counts[0]) <= min(best.values()):
            continue
        for output in product(*choices):
            a, b = [sum(row[v] for row, v in zip(matrix, output)) for matrix in counts]
            if a <= min(best.values()):
                continue
            scores = {"reset": a, "unknown": min(a, b)}
            if a > best["drop"] or min(a, b) > best["unknown_drop"]:
                _, (d0, d1) = trace_scores(codes, labels, transition, output)
                scores.update(drop=min(d0), unknown_drop=min(min(d0), min(d1)))
            for name, score in scores.items():
                if score > best[name]:
                    best[name] = score
                    winners[name] = {"correct": score, "next": list(transition),
                                     "emit": list(output)}
    return winners


def suffix_frontier(codes, labels):
    """Exact hindsight ceilings at every distinct improvement in suffix length."""
    rows = []
    # Left-fill with the first code, not a special 'start' symbol that
    # would directly expose the number of events since reset.
    padded = (codes[0],) * (len(codes) - 1) + tuple(codes)
    for width in range(1, len(codes) + 1):
        counts = defaultdict(Counter)
        for i, label in enumerate(labels, start=len(codes)):
            history = padded[i - width:i]
            counts[history][label] += 1
        correct = sum(max(row.values()) for row in counts.values())
        if not rows or rows[-1][1] != correct:
            rows.append([width, correct, len(counts)])
        if correct == len(codes):
            break
    return rows


def assay(codes, labels):
    winners = optimize(codes, labels)
    selected = winners["reset"]
    ceiling, multiplicity = reset_multiplicity(codes, labels)
    check_replay(selected["correct"], ceiling, "reset ceiling")
    full, deleted = trace_scores(codes, labels, selected["next"], selected["emit"])
    return {
        "raw": sum(x == y for x, y in zip(codes, labels, strict=True)),
        "two_state": winners,
        "optimal_reset_tables": multiplicity,
        "fixed_reset_solution": {
            "both_starts": full,
            "deletion_histogram_start_zero": {
                str(v): n for v, n in sorted(Counter(deleted[0]).items())
            },
        },
        "suffix_width_correct_contexts": suffix_frontier(codes, labels),
    }


def evidence():
    digest, frozen, report = inputs()
    check_replay(digest, PLAN_SHA, "original audit plan")
    meter = ROOT / "results/hardware-leak-localization.json.gz"
    check_replay(sha256(meter.read_bytes()).hexdigest(), METER_SHA, "meter archive")
    seconds = frozen["seconds"]
    first, second = report["meter_onsets"]
    labels = [2 * (t >= first) + (t >= second) for t in seconds]
    streams = {k: [2 * x + y for x, y in pairs] for k, pairs in frozen["flags"].items()}
    return {"study": "evidence-ablation", "scope": "retrospective frozen replay",
            "plan_sha256": digest, "meter_sha256": METER_SHA,
            "seconds": len(seconds), "meter_onsets": [first, second],
            "methods": {k: assay(codes, labels) for k, codes in streams.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="compare with tracked evidence")
    args = parser.parse_args()
    result = evidence()
    if args.verify:
        check_replay(read_report(REPORT), result, "evidence-ablation")
        print(f"Verified {len(result['methods'])} interfaces on {result['seconds']} seconds.")
    else:
        print(encode_report(result), end="")


if __name__ == "__main__":
    main()

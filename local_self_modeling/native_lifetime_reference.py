"""Reconstruct schedules from scalar rule tables, without the archived task masks."""

from random import Random

from .evidence import check_replay
from .joint_emergence import ROOT
from .rule_formation_reference import evaluate, tables
from .validation import read_validation


def outcomes():
    # Byte codes index the three retention bits. Only explicit successes and
    # failures interchange on drift. A timeout cannot turn into a success.
    results = []
    for word in range(262144):
        program = tables(word)
        pattern = bytearray()
        for body in range(4):
            trace = []
            evaluate(program, body, trace)
            pattern.extend([1 - trial["success"] for trial in trace] if trace else [2] * 4)
        results.append(bytes(pattern))
    return results


def replay(patterns, initial, rng, phase, inversion, length=256, rows=None):
    spent, state = divmod(initial, 2097152)
    entry = None
    perfect = bytes([inversion]) * 16
    for t in range(length):
        noise = rng.randrange(21)
        gate, program = divmod(state, 262144)
        pattern = patterns[program]
        if entry is None and gate % 2 and pattern == perfect:
            entry = t
        pos = (phase + t) % 16
        kind = pattern[pos]
        if kind != 2:
            kind ^= inversion
        if kind:
            spent += 1
        exhausted = spent == 16
        changed = exhausted or gate // 2**kind % 2 == 0
        if changed:
            state ^= 2**noise
            spent = 0
        if rows is not None:
            row = rows[t]
            check_replay([row[0], row[1][-1], row[2][1:], row[3]],
                         [noise, int(kind != 2), [int(kind == 0), int(exhausted), int(changed)],
                          state + 2097152 * spent], f"independent pulse {phase + t}")
    gate, program = divmod(state, 262144)
    if entry is None and gate % 2 and patterns[program] == perfect:
        entry = length
    return [entry, state + spent * 2097152]


def audit(report):
    patterns = outcomes()
    paired = []
    for seed in range(16384):
        rng = Random(seed)
        initial = replay(patterns, 0, rng, 0, 0)
        paired.append([initial, replay(patterns, initial[1], rng, 256, 1)])
    check_replay(report["screen"]["paired"], paired, "paired screens")
    candidates = [(a[0], i) for i, (a, _) in enumerate(paired) if a[0] is not None]
    recovery = []
    if candidates:
        first, seed = min(candidates)
        for second in range(16384, 32768):
            recovery.append(replay(patterns, paired[seed][0][1], Random(second), first + 16, 1))
        options = [(entry, i + 16384) for i, (entry, _) in enumerate(recovery) if entry is not None]
        delay, second = min(options, default=(240, 16384))
        chosen = [seed, first + 16, second, delay + 16]
    else:
        chosen = [0, 256, None, 256]
    check_replay(report["screen"]["recovery"], recovery, "recovery bank")
    expected = [chosen]
    censored = next((i for i, (a, _) in enumerate(paired) if a[0] is None), None)
    if censored is not None:
        expected.append([censored, 32, None, 0])
    check_replay([[r[k] for k in ("seed", "before", "second_seed", "after")] for r in report["runs"]],
                 expected, "declared demonstrations")
    for run in report["runs"]:
        for order in run["orders"].values():
            rows = order["rows"]
            cut = run["before"]
            check_replay(len(rows), cut + run["after"], "unbroken timeline")
            rng = Random(run["seed"])
            state = replay(patterns, 0, rng, 0, 0, cut, rows)[1]
            if run["second_seed"] is not None:
                rng = Random(run["second_seed"])
            replay(patterns, state, rng, cut, 1, run["after"], rows[cut:])
            if run["second_seed"] is not None:
                check_replay(all(row[2][1] and not row[2][3] for row in rows[cut-16:cut]), True,
                             "unmodified standard cycle")
                if options:
                    check_replay(all(row[2][1] and not row[2][3] for row in rows[-16:]), True,
                                 "unmodified inverted cycle")


def audit_paired(report):
    source = read_validation(ROOT / "results" / "native-lifetime.json.gz")
    paired = source["screen"]["paired"]
    seeds = [i for i, (a, b) in enumerate(paired) if a[0] is not None and b[0] is not None]
    check_replay([run["seed"] for run in report["runs"]], seeds, "all paired successes")
    patterns = outcomes()
    for run in report["runs"]:
        for order in run["orders"].values():
            rows = order["rows"]
            check_replay(len(rows), 512, "paired task count")
            rng = Random(run["seed"])
            first = replay(patterns, 0, rng, 0, 0, rows=rows[:256])
            second = replay(patterns, first[1], rng, 256, 1, rows=rows[256:])
            check_replay([first, second], paired[run["seed"]], "paired lifetime replay")

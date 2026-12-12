"""Scale the late-query state bound independently of the learning mechanism."""

from hashlib import sha256
from pathlib import Path

from .evidence import check_replay
from .validation import read_json

PLAN = Path(__file__).resolve().parents[1] / "experiments/late-capacity.json"


def partitions(size, prefix=(0,)):
    if len(prefix) == size:
        yield prefix
    else:
        for label in range(max(prefix) + 2):
            yield from partitions(size, prefix + (label,))


def census(n, q):
    histogram = [0] * (2**n + 1)
    perfect = histogram.copy()
    witnesses = {}
    for labels in partitions(2**n):
        k = max(labels) + 1
        histogram[k] += 1
        seen = {}
        for body, label in enumerate(labels):
            first = seen.setdefault(label, body)
            diff = (first ^ body) & (2**q - 1)
            if diff:
                if k < 2**q:
                    witnesses.setdefault(str(k), [list(labels), first, body, (diff & -diff).bit_length() - 1])
                break
        else:
            perfect[k] += 1
    return {"all": histogram, "perfect": perfect, "conflicts": witnesses}


def deploy(q, prefix):
    rows = []
    for body in range(2**q):
        bits = []
        for i in range(q):
            bit = body >> i & 1
            bits.append(bit ^ bits[-1] if prefix and i else bit)
        outcomes = []
        for flip in (0, 1):
            stored = [bits[0] ^ flip, *bits[1:]]
            for i in range(q):
                predicted = stored[i] ^ stored[i - 1] if prefix and i else stored[i]
                for goal in (0, 1):
                    route = predicted ^ goal
                    outcomes.append((body >> i & 1) ^ route)
        rows.append([bits, outcomes])
    return rows


def evidence():
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    cases = [{"n": n, "q": q, **census(n, q)} for n in plan["lanes"] for q in sorted({1, n})]
    return {"plan": plan, "sha256": sha256(raw).hexdigest(), "cases": cases,
            "deployments": {m: [deploy(n, m == "prefix_xor") for n in plan["lanes"]]
                            for m in plan["materials"]}}


def stirling(size):
    counts = [1]
    for _ in range(size):
        counts = [0] + [counts[k - 1] + k * v for k, v in enumerate(counts[1:] + [0], 1)]
    return counts


def verify(report):
    raw = PLAN.read_bytes()
    expected = {"plan": read_json(raw), "sha256": sha256(raw).hexdigest(), "cases": [], "deployments": {}}
    for n, q in ((1, 1), (2, 1), (2, 2), (3, 1), (3, 3)):
        # Each task-equivalence class can be partitioned independently.
        perfect = [1]
        group = stirling(2**(n - q))
        for _ in range(2**q):
            counts = [0] * (len(perfect) + len(group) - 1)
            for i, a in enumerate(perfect):
                for j, b in enumerate(group):
                    counts[i + j] += a * b
            perfect = counts
        conflicts = report["cases"][len(expected["cases"])]["conflicts"]
        check_replay(sorted(conflicts), [str(i) for i in range(1, 2**q)], "insufficient capacities")
        for key, (labels, a, b, lane) in conflicts.items():
            check_replay(len(labels), 2**n, "record map")
            check_replay(sorted(set(labels)), list(range(int(key))), "capacity")
            if not (0 <= a < b < 2**n and 0 <= lane < q and labels[a] == labels[b]
                    and (a // 2**lane) % 2 != (b // 2**lane) % 2):
                raise ValueError("invalid collision")
        expected["cases"].append({"n": n, "q": q, "all": stirling(2**n),
                                  "perfect": perfect, "conflicts": conflicts})
    for material in ("latches", "prefix_xor"):
        tables = []
        for n in (1, 2, 3):
            rows = []
            for x in range(2**n):
                bits = list(map(int, f"{x:0{n}b}"[::-1]))
                width = 1
                if material == "prefix_xor":
                    bits = [sum(bits[:i + 1]) % 2 for i in range(n)]
                    width = min(2, n)
                rows.append([bits, [0, 1] * n + [1, 0] * width + [0, 1] * (n - width)])
            tables.append(rows)
        expected["deployments"][material] = tables
    check_replay(report, expected, "late capacity")
    return len(expected["cases"])

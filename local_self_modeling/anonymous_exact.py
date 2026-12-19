"""Exact small shared-state minima with unrestricted success edits.

Tables use index 4*q+2*m+g and digit a+2*b+4*q'. The state of an
indexed witness is q*2**n + sum(m_i * 2**i). Each edge is 2*i+g.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

from .anonymous_capacity import ranks, replay
from .anonymous_memory import machine
from .anonymous_suffix import worst_word
from .mistake_memory import longest
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]


def expand(spec):
    """Expand a rule invariant under complementing the local bit."""
    if "rule" in spec:
        return spec["rule"]
    slots = spec["slots"]

    def edit(q, m, g):
        v = slots[2*q+g]
        return m ^ (v & 1), m ^ (v//2 % 2), v//4

    return machine(len(slots)//2, edit)


def find_cycle(rule, z, k, r):
    """Retain the actual body and goal sequence for a repeatable mistake cycle."""
    n = len(z)
    graph = []
    for q, x in product(range(len(rule)//4), range(1 << n)):
        row = []
        for i in range(n):
            m = x >> i & 1
            for g in range(2 if i < k else 1):
                d = rule[4*q+2*m+g]
                if d % 2 != z[i] ^ (r*g):
                    updated = x ^ ((d//2 % 2 ^ m) << i)
                    row.append((2*i+g, ((d//4) << n)+updated))
        graph.append(row)
    result = longest(graph)
    if result["maximum"] is not None:
        raise ValueError("no physical cycle")
    start, word = result["initial"], result["cycle"]
    initial = [start >> n, [start >> i & 1 for i in range(n)]]
    if replay(rule, r, z, *initial, [divmod(p, 2) for p in word]) != initial:
        raise ValueError("cycle does not close")
    return dict(z=list(z), r=r, start=start, word=word)


def evaluate(rule, n, k):
    """Do not extrapolate from equal goal access to restricted bodies."""
    for a, e, r in product(range(1, k), range(n-k+1), range(2)):
        counts = (a, k-a, e, n-k-e)
        if None in ranks(rule, counts, r).values():
            z = [0]*a+[1]*(k-a)+[0]*e+[1]*(n-k-e)
            return dict(n=n, k=k, maximum=None, cycle=find_cycle(rule, z, k, r))
    return worst_word(rule, n, k)


def three_state_scan():
    """Enumerate every normalized rule that works on two representatives."""
    with TemporaryDirectory() as tmp:
        exe = Path(tmp)/"scan"
        run(["g++", "-std=c++17", "-O3", ROOT/"scripts/scan_three_states.cpp",
             "-o", exe], check=True)
        result = run([exe], capture_output=True, text=True, check=True)
    prefixes = [list(map(int, line.split())) for line in result.stderr.splitlines()]
    histogram, records = Counter(), []
    for line in result.stdout.splitlines():
        rule = list(map(int, line.split()))
        values = [ranks(rule, (1, 1), r) for r in (0, 1)]
        if any(None in v.values() for v in values):
            raise ValueError("spurious survivor")
        costs = [max(v.values()) for v in values]
        histogram[max(costs)] += 1
        counterexample = evaluate(rule, 3, 2)
        if counterexample["maximum"] is not None:
            raise ValueError("new three-state solution after adding one body")
        records.append(dict(rule=rule, costs=costs, cycle=counterexample["cycle"]))
    if len(records) != sum(row[-1] for row in prefixes):
        raise ValueError("missing three-state survivor")
    return dict(candidates=2*16*5**12, prefixes=prefixes,
                histogram=sorted(histogram.items()), survivors=records)


def study(plan, **_):
    from scripts.audit_anonymous_order import audit

    files = ("anonymous-small-scan", "anonymous-strip", "anonymous-exact-checks")
    inputs = {name: (ROOT/f"experiments/{name}.json").read_bytes() for name in files}
    checks = read_json(inputs["anonymous-exact-checks"])
    certificate = audit()
    for key in ("formula", "proof"):
        if certificate[key] != checks[key+"_sha256"]:
            raise ValueError("order refutation digest mismatch")
    extension = []
    for spec in checks["candidates"]:
        k, rule = spec["k"], expand(spec)
        extension.append(dict(rule=rule, panels=[evaluate(rule, n, k) for n in range(k, k+4)]))
    return dict(inputs={name: sha256(raw).hexdigest() for name, raw in inputs.items()},
                scan=three_state_scan(), order=certificate, extension=extension)

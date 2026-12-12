"""Scalar matched-history replay with actual removal of state variables."""

from hashlib import sha256
from itertools import combinations, product

from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation

BODIES = tuple(product(range(2), repeat=2))


def minimal(accepted):
    return [m for m in sorted(accepted) if all(m ^ (1 << i) not in accepted
                                               for i in range(m.bit_length()) if m >> i & 1)]


def scalar(row):
    cells = row["cells"]
    p, a, r, output = row["outputs"]
    n = len(cells)

    def tick(values, reply=0, j=0, g=0):
        ports = dict(enumerate((0, reply, j, g)))
        ports.update({k+4: v for k, v in values.items()})
        return {k: t // 2**(2*ports.get(x, 0)+ports.get(y, 0)) % 2
                for k, (x, y, t) in enumerate(cells) if k in values}

    def prepare(body, deleted=None):
        values = {k: 0 for k in range(n) if k != deleted}
        for _ in range(2):
            values = tick(values, int(body[values[p]] == values[a]))
            if values[r]:
                return values
        return None

    def actions(values, first, second):
        middle = tick(tick(values, j=first), j=second)
        return [tick(middle, g=g)[output] for g in (0, 1)]

    states = [prepare(body) for body in BODIES]
    codes = [[], [], []]
    for k in range(n):
        column = tuple(s[k] ^ states[0][k] for s in states)
        for idx, pattern in enumerate(((0,0,1,1), (0,1,0,1), (0,1,1,0))):
            if column == pattern:
                codes[idx].append(k)
    distinguishing = set()
    for mask in range(1, 2**n):
        if all(any(mask & 2**i and x[i] != y[i] for i in range(n)) for x, y in combinations(states, 2)):
            distinguishing.add(mask)
    # The family of selective replacements need not be upward closed.
    tests = []
    for channel in (0, 1):
        receipts = []
        selective = []
        for mask in range(1, 2**n):
            bits = []
            for index, body in enumerate(BODIES):
                donor = states[index ^ (2-channel)]
                modified = {k: donor[k] if mask & 2**k else states[index][k] for k in range(n)}
                for j in (0, 1):
                    bits.extend((route + body[j]) % 2 == g for g, route in enumerate(actions(modified, j, j)))
            receipts.append(sum(2**pos for pos, bit in enumerate(bits) if bit))
            if all(value == (pos//2 % 2 != channel) for pos, value in enumerate(bits)):
                if not any(mask & prior == prior for prior in selective):
                    selective.append(mask)
        tests.append(dict(receipts=receipts, minimal=selective))
    deletion = []
    for k in range(n):
        if k in row["outputs"]:
            deletion.append(None)
            continue
        score = 0
        for body in BODIES:
            reduced = prepare(body, k)
            if reduced is not None:
                for j in range(2):
                    score += sum(route == (g ^ body[j]) for g, route in enumerate(actions(reduced, j, j)))
        deletion.append(score)
    parity = [sum(route == ((g + sum(body)) % 2) for body, values in zip(BODIES, states)
                  for g, route in enumerate(actions(values, j, 1-j))) for j in range(2)]
    return dict(seed=row["seed"], codes=codes, separating=minimal(distinguishing), swaps=tests,
                deletion=deletion, parity=parity)


def verify(report):
    path = ROOT / "results" / "active-cell-persistence.json.gz"
    source = read_validation(path)
    groups = [[scalar(row) for row in group["runs"] if row["score"] == 16] for group in source["groups"]]
    check_replay(list(map(len, groups)), [35, 179], "registered hit counts")
    check_replay(report, dict(protocol("active-cell-organization"), source_sha256=sha256(path.read_bytes()).hexdigest(),
                              groups=groups), "active organization")
    return sum(map(len, groups))

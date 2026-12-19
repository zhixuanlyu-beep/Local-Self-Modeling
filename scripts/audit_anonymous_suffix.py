"""Verify suffix obstructions in the original, indexed world space."""
from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path
import gzip
import json

ROOT = Path(__file__).resolve().parents[1]
BITS = (0, 1)


def require(test, message):
    if not test:
        raise ValueError(message)


def indexed(n, k):
    """Keep the complete local assignment x and the full label vector z."""
    states = [(r, z, x) for r, z, x in product(BITS, range(1 << n), range(1 << n))
              if z % (1 << k) not in (0, (1 << k)-1)]
    moves = [[{} for _ in range(4)] for _ in range(4)]
    for i, (r, z, x) in enumerate(states):
        for b in range(n):
            m = (x >> b) & 1
            for g in range(1+(b < k)):
                a = 1-(((z >> b) & 1) ^ (g*r))
                for result in BITS:
                    shift = (result-m)*(1 << b)
                    masks = moves[2*m+g][2*a+result]
                    masks[shift] = masks.get(shift, 0) | (1 << i)
    return (1 << len(states))-1, moves


def indexed_orientation(n, k):
    """Track every mismatch bit. Choose any fixed covering labels once."""
    moves = [[{} for _ in range(4)] for _ in range(2)]
    for r, x in product(BITS, range(1 << n)):
        idx = (r << n)+x
        for i in range(n):
            u = (x >> i) & 1
            for g in range(1+int(i < k)):
                d = 1 ^ u ^ (g*r)
                for f in BITS:
                    delta = ((x ^ (f << i))-x)
                    masks = moves[g][2*d+f]
                    masks[delta] = masks.get(delta, 0) | (1 << idx)
    return (1 << (2 << n))-1, moves


def refutation(proof, orientation=False):
    n, k, wanted = proof["n"], proof["k"], proof["ceiling"]+1
    full, moves = (indexed_orientation if orientation else indexed)(n, k)
    nodes = proof["nodes"]
    require(proof["root"] == len(nodes), "root")
    # Maintain only suffix lengths that some descendant leaf will read.
    needed = [{wanted}]
    shortest, longest = [0], [0]
    for idx, (question, *children) in enumerate(nodes, start=1):
        require(question in range(len(moves)) and len(children) == 4, "question")
        require(all(0 <= c < idx for c in children), "cyclic or missing proof node")
        needed.append({length-1 for c in children for length in needed[c] if length > 1})
        shortest.append(1+min(shortest[c] for c in children))
        longest.append(1+max(longest[c] for c in children))
    require(not needed[-1] and shortest[-1] >= wanted, "leaf reached too early")
    needed = [sorted(x) for x in needed]
    reached = set()

    @cache
    def update(mask, q, answer):
        new = 0
        for delta, valid in moves[q][answer].items():
            possible = mask & valid
            new |= possible << delta if delta >= 0 else possible >> -delta
        return new

    @cache
    def visit(idx, masks):
        if not idx:
            require(len(masks) == 1 and masks[0] != 0, "no physical suffix at leaf")
            return
        reached.add(idx)
        by_length = dict(zip(needed[idx], masks, strict=True))
        by_length[0] = full
        q, *children = nodes[idx-1]
        for answer, child in enumerate(children):
            data = tuple(update(by_length[t-1], q, answer) for t in needed[child])
            visit(child, data)

    visit(len(nodes), ())
    require(len(reached) == len(nodes), "unreachable policy nodes")
    update.cache_clear()
    visit.cache_clear()
    return shortest[-1], longest[-1], full.bit_length()


def check_machine(entry):
    """Count every failure, deleting from the end by longest path layers."""
    n, k, rule, limit = entry["n"], entry["k"], entry["rule"], entry["maximum"]
    require(len(rule) % 4 == 0 and all(type(d) is int and 0 <= d < len(rule) for d in rule),
            "invalid table")
    maximum = -1
    size = (len(rule)//4) << n
    for r, z in product(BITS, range(1 << n)):
        if z % (1 << k) in (0, (1 << k)-1):
            continue
        targets = []
        for s in range(size):
            q, x = divmod(s, 1 << n)
            row = []
            for b in range(n):
                m = x >> b & 1
                for g in range(1+int(b < k)):
                    digit = rule[4*q+2*m+g]
                    if digit % 2 != ((z >> b) & 1) ^ (g*r):
                        local = x ^ ((m ^ (digit >> 1 & 1)) << b)
                        row.append(((digit >> 2) << n)+local)
            targets.append(row)
        remaining = set(range(size))
        for d in range(limit+1):
            remaining = {s for s in remaining if any(t in remaining for t in targets[s])}
            if not remaining:
                maximum = max(maximum, d)
                break
        require(not remaining, "machine exceeds claimed cost")
    require(maximum == limit, "non-sharp upper")
    w = entry["witness"]
    q, x = w["initial"], list(w["local"])
    for b, g in w["word"]:
        require(0 <= b < n and g in range(1+int(b < k)), "invalid query")
        q, edit = divmod(rule[4*q+2*x[b]+g], 4)
        x[b], a = divmod(edit, 2)
        require(a != w["z"][b] ^ (g*w["r"]), "not a failure")
    require([q, x] == w["final"] and len(w["word"]) == maximum, "witness")


def audit():
    with gzip.open(ROOT/"results/anonymous-suffix.json.gz") as handle:
        data = json.load(handle)
    protocol = (ROOT/"experiments/anonymous-suffix.json").read_bytes()
    source = (ROOT/"experiments/anonymous-suffix-tables.json").read_bytes()
    require(data["sha256"] == sha256(protocol).hexdigest() and data["protocol"] == json.loads(protocol),
            "protocol mismatch")
    evidence, plan = data["result"], json.loads(source)
    require(evidence["tables_sha256"] == sha256(source).hexdigest(), "candidate mismatch")
    total = 0
    for proof, spec in zip(evidence["lower"], plan["lower"], strict=True):
        require([proof[name] for name in ("n", "k", "ceiling", "lookahead")] == spec, "lower spec")
        refutation(proof)
        total += len(proof["nodes"])
    for upper, spec in zip(evidence["upper"], plan["upper"], strict=True):
        if "rule_name" in spec:
            require(upper["rule"] == plan[spec["rule_name"]], "named upper rule")
        if "rule" in spec:
            require(upper["rule"] == spec["rule"], "upper rule")
        require([upper["n"], upper["k"], upper["maximum"]] ==
                [spec["n"], spec["k"], spec["cost"]], "upper spec")
        check_machine(upper)
    print(f"Verified {total:,} suffix nodes and {len(evidence['upper'])} learners on indexed states.")


if __name__ == "__main__":
    audit()

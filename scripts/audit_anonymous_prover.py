"""An indexed audit of general suffix strategies, independent of the solver.

Bit z*2**n+x refers to one complete label vector z and local word x. Keep
the two relations in separate bitsets, sharing equal sets as integer IDs.
No state-count quotient, compiled proof search or learned rule is needed.
"""
from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path
import gzip
import json

ROOT = Path(__file__).resolve().parents[1]


def require(value, message):
    if not value:
        raise ValueError(message)


def physical_moves(n, k):
    """Transition masks for each (goal, label, local read, local write)."""
    width = 1 << n
    full = 0
    moves = [{} for _ in range(16)]
    local = [[sum(1 << x for x in range(width) if (x >> i) & 1 == m)
              for m in (0, 1)] for i in range(n)]
    for z in range(width):
        if z % (1 << k) in (0, (1 << k)-1):
            continue
        full |= ((1 << width)-1) << (z*width)
        for i in range(n):
            for m, g, b in product(range(2), range(1+int(i < k)), range(2)):
                delta = (b-m)*(1 << i)
                code = 8*g+4*((z >> i) & 1)+2*m+b
                masks = moves[code]
                masks[delta] = masks.get(delta, 0) | (local[i][m] << (z*width))
    return full, moves


def replay(proof, follow=False):
    n, k, height = proof["n"], proof["k"], proof["ceiling"]+1
    require(not proof["orientation"] and 2 <= k <= n and height >= 2, "wrong class")
    nodes = proof["nodes"]
    require(proof["root"] == len(nodes) and nodes, "invalid root")
    lengths, shortest, longest, paths = [{height}], [0], [0], [1]
    for j, (q, *children) in enumerate(nodes, 1):
        require(q in range(4) and len(children) == 4 and all(c in range(j) for c in children),
                "invalid question or reference")
        if follow:
            for a, c in enumerate(children):
                require(not c or nodes[c-1][0]//2 == a % 2, "broke last-written read")
        lengths.append({x-1 for c in children for x in lengths[c] if x > 1})
        shortest.append(1+min(shortest[c] for c in children))
        longest.append(1+max(longest[c] for c in children))
        paths.append(sum(paths[c] for c in children))
    require(shortest[-1] >= height and not lengths[-1], "too few questions")
    lengths = [sorted(group) for group in lengths]
    full, moves = physical_moves(n, k)
    sets, number = [0, full], {0: 0, full: 1}
    reached = bytearray(len(nodes)+1)

    @cache
    def after(group, key):
        mask = sets[group]
        out = 0
        for delta, valid in moves[key].items():
            source = valid & mask
            out |= source << delta if delta >= 0 else source >> -delta
        if out not in number:
            number[out] = len(sets)
            sets.append(out)
        return number[out]

    @cache
    def visit(j, state):
        reached[j] = 1
        if not j:
            require(len(state) == 1 and state[0] != (0, 0), "impossible physical suffix")
            return
        lookup = dict(zip(lengths[j], state, strict=True))
        lookup[0] = (1, 1)
        q, *children = nodes[j-1]
        for a, c in enumerate(children):
            # A failed command fixes the chosen label given the relation.
            key = 8*(q % 2)+4*(1-a//2)+(q & 2)+(a & 1)
            other = key ^ (4*(q % 2))
            visit(c, tuple((after(lookup[x-1][0], key), after(lookup[x-1][1], other))
                           for x in lengths[c]))

    visit(len(nodes), ())
    require(all(reached), "unreachable strategy")
    indexed = 2*full.bit_count()
    require(indexed == (2**k-2)*2**(2*n-k+1), "population count")
    summary = dict(shortest=shortest[-1], longest=longest[-1], paths=paths[-1], indexed=indexed)
    visit.cache_clear()
    after.cache_clear()
    return summary


def check_example(proof, row):
    if __package__:
        from .audit_anonymous_scale import validate_rule
    else:
        from audit_anonymous_scale import validate_rule
    n, k, height, size = row["case"]
    rule, example = row["rule"], row["example"]
    require((n, k, height, size) ==
            (proof["n"], proof["k"], proof["ceiling"]+1, proof["root"]), "case")
    slots = [v for i, v in enumerate(rule) if not i & 2]
    require(len(rule) % 4 == 0 and all(d == rule[i ^ 2] ^ 3 for i, d in enumerate(rule)),
            "non-oriented example table")
    require(max(validate_rule(slots, n, k, r, height) for r in range(2)) == height, "sharpness")
    q, j, history = 0, size, []
    while j:
        question, *children = proof["nodes"][j-1]
        digit = rule[4*q+question]
        history.append((q, question))
        q, j = digit//4, children[2*(digit & 1)+(digit >> 1 & 1)]
    require(len(history) == height+example["skipped"], "skip count")
    q, bits, z = example["initial"], example["local"].copy(), example["z"]
    r = example["r"]
    require(len(bits) == len(z) == n and set(bits+z+[r]) == {0, 1} and set(z[:k]) == {0, 1},
            "bad labels")
    require(len(example["word"]) == height, "wrong challenge length")
    tail = history[-height:]
    last = None
    for (i, g), expected in zip(example["word"], tail, strict=True):
        require(i in range(n) and g in range(1+int(i < k)), "ineligible body")
        require((q, 2*bits[i]+g) == expected, "paper branch")
        require(last is None or bits[i] == last, "unexpected read")
        digit = rule[4*q+2*bits[i]+g]
        require(digit & 1 != z[i] ^ (r*g), "success")
        q, last = digit//4, digit >> 1 & 1
        bits[i] = last
    require([q, bits] == example["final"], "final state")


def audit():
    raw = (ROOT/"experiments/anonymous-proof-search.json").read_bytes()
    plan = (ROOT/"experiments/anonymous-proof-checks.json").read_bytes()
    checks = json.loads(plan)
    source = (ROOT/"results/certificates/anonymous-follow.json.gz").read_bytes()
    upper = (ROOT/"results/certificates/anonymous-scale.json.gz").read_bytes()
    require(checks["graphs"] == sha256(source).hexdigest(), "certificate digest")
    require(checks["upper"] == sha256(upper).hexdigest(), "upper digest")
    report = (ROOT/"results/anonymous-proof-search.json.gz").read_bytes()
    archive = json.loads(gzip.decompress(report))
    require(archive["sha256"] == sha256(raw).hexdigest() and archive["protocol"] == json.loads(raw),
            "protocol")
    result = archive["result"]
    require(result["manifest"] == sha256(plan).hexdigest(), "manifest")
    total = paths = 0
    for proof, row, case in zip(json.loads(gzip.decompress(source)),
                                result["records"], checks["cases"], strict=True):
        require(row["case"] == case, "case mismatch")
        stats = replay(proof, follow=True)
        require(all(stats[name] == row[name] for name in ("shortest", "longest", "paths")),
                "invalid graph summary")
        check_example(proof, row)
        total += len(proof["nodes"])
        paths += stats["paths"]
    print(f"Verified {total:,} last-write questions, {paths:,} response paths "
          f"and {len(result['records'])} sharp indexed challenges.")


if __name__ == "__main__":
    audit()

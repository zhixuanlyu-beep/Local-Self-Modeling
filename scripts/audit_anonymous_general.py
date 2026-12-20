"""Independent mixed-radix CNF reconstruction and indexed path checks."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import gzip
import json

if __package__:
    from . import anonymous_refutations as proofs, audit_anonymous_order
else:
    import anonymous_refutations as proofs
    import audit_anonymous_order

ROOT = Path(__file__).resolve().parents[1]
BITS = (0, 1)


def require(value, message):
    if not value:
        raise ValueError(message)


def scenarios():
    full = [(1, 2, 0, 1), (1, 2, 1, 0), (2, 1, 0, 1), (2, 1, 1, 0)]
    smaller = [(1, 1, 0, 0), (1, 2, 0, 0), (1, 1, 0, 1), (2, 1, 0, 0), (1, 1, 1, 0)]
    for groups in full:
        for relation in BITS:
            yield groups, relation
    for relation in BITS:
        for groups in smaller:
            yield groups, relation


def rule_constraints(sign, choices):
    # Independently enumerate failure transitions as integers.
    x = 0
    for slot in range(20):
        q, mg = divmod(slot, 4)
        read, g = divmod(mg, 2)
        options = []
        for d in sorted(range(20), key=lambda code: (code & 1, code)):
            if d//2 == slot//2:
                continue
            if (q == 0 and d % 2 != read) or (q == 1 and d % 2 != g ^ sign ^ read):
                continue
            x += 1
            options.append((d, x))
            if d >= 12:
                yield [-x]+[v for row in choices for a, v in row if a//4+1 == d//4]
        yield [v for _, v in options]
        for j, (_, v) in enumerate(options):
            for _, u in options[j+1:]:
                yield [-v, -u]
        choices.append(options)
    require(x == 288, "choice count")

    for mask in range(1, 31):
        source = {i for i in range(5) if (1 << i) & mask}
        yield [v for i, row in enumerate(choices) if i//4 in source
               for d, v in row if d//4 not in source]

    def cost(src, dst):
        # The three target classes in order are self, other decoder and unnamed.
        kind = 0 if src//4 == dst//4 else (1 if dst < 8 else 2)
        return 2*kind+int((src & 2) != (dst & 2))

    for slot in range(2, 8, 2):
        for a, v in choices[0]:
            for b, u in choices[slot]:
                if cost(slot, b) < cost(0, a):
                    yield [-v, -u]


def literals(sign):
    choices = []
    yield from rule_constraints(sign, choices)
    x = 288
    for groups, r in scenarios():
        steps = [1]
        for n in reversed(groups):
            steps.insert(0, (n+1)*steps[0])
        size = 5*steps[0]

        # Rank a pair lexicographically, without constructing any order matrix.
        def edge(a, b):
            require(a != b, "self-loop among permitted transitions")
            if a > b:
                return -edge(b, a)
            return x+a*(2*size-a-1)//2+b-a

        for a in range(size):
            for b in range(a+1, size):
                ab = edge(a, b)
                for c in range(b+1, size):
                    bc, ac = edge(b, c), edge(a, c)
                    yield [ab, bc, -ac]
                    yield [-ab, -bc, ac]

        for state in range(size):
            q = state//steps[0]
            for i, num in enumerate(groups):
                jump = steps[i+1]
                ones = state//jump % (num+1)
                for m, g in product(BITS, repeat=2):
                    if (g and i >= 2) or (ones == 0 if m else ones == num):
                        continue
                    for code, v in choices[4*q+2*m+g]:
                        if (code+i+r*g) % 2:
                            update = (code//4-q)*steps[0]+((code & 2)//2-m)*jump
                            yield [-v, edge(state, state+update)]
        x += size*(size-1)//2
    require(x == 19688, "order count")


def independent(sign, output=None):
    h = sha256()

    def emit(s):
        data = s.encode("ascii")
        h.update(data)
        if output is not None:
            output.write(data)

    emit("p cnf 19688 696504\n")
    count = 0
    for row in literals(sign):
        count += 1
        emit(" ".join(map(str, row))+" 0\n")
    require(count == 696504, "clause count")
    return dict(sign=sign, clauses=count, variables=19688, sha256=h.hexdigest())


def small_orbits():
    """Orbit sizes by an explicit permutation of the first two states and both bits."""
    with gzip.open(ROOT/"results/anonymous-exact.json.gz") as src:
        data = json.load(src)["result"]["scan"]["survivors"]
    rules = {tuple(row["rule"]) for row in data}
    require(len(rules) == 4872, "small controls")
    results = []
    for s in BITS:
        orbits = set()
        for rule in rules:
            if rule[4] % 2 != s:
                continue
            orbit = set()
            for swap, invert in product(BITS, repeat=2):
                subst = (swap, 1-swap, 2)
                new = [None]*12
                for src, code in enumerate(rule):
                    v = 4*subst[src//4]+((src % 4) ^ (2*invert))
                    b = ((code >> 1) & 1) ^ invert
                    a = (code & 1) ^ invert ^ (swap*(s ^ (src & 1)))
                    new[v] = 4*subst[code//4]+2*b+a
                require(tuple(new) in rules, "symmetry left the feasible set")
                orbit.add(tuple(new))
            orbits.add(frozenset(orbit))
        sizes = Counter(map(len, orbits))
        results.append(dict(sign=s, multiplicity=[list(p) for p in sorted(sizes.items())]))
    return results


def indexed(rule, n, k):
    """Compute the longest path on actual bit vectors, with no group abstraction."""
    maxima = []
    for labels in product(BITS, repeat=n):
        if len(set(labels[:k])) < 2:
            continue
        for r in BITS:
            memo = {}

            def dfs(q, bits):
                key = q, bits
                if key in memo:
                    require(memo[key] is not None, "positive control has a cycle")
                    return memo[key]
                memo[key] = None
                height = 0
                for i, z in enumerate(labels):
                    read = bits >> i & 1
                    for g in range(1+int(i < k)):
                        code = rule[4*q+2*read+g]
                        if (code & 1) == z ^ (r*g):
                            continue
                        change = int(read != (code//2) % 2)
                        height = max(height, 1+dfs(code//4, bits ^ (change << i)))
                memo[key] = height
                return height

            maxima.append(max(dfs(q, bits) for q in range(len(rule)//4) for bits in range(1 << n)))
    return max(maxima)


def loop(rule, row):
    z, r = row["z"], row["r"]
    require(len(z) == 4 and set(z[:3]) == {0, 1} and r in BITS and row["word"], "bad loop")
    q, bits = divmod(row["start"], 16)
    for letter in row["word"]:
        i, g = divmod(letter, 2)
        require(0 <= i < 4 and (not g or i < 3), "unavailable goal")
        m = bits >> i & 1
        d = rule[4*q+2*m+g]
        require(d % 2 != z[i] ^ (r*g), "not an error")
        bits ^= (m ^ (d//2 % 2)) << i
        q = d//4
    require(16*q+bits == row["start"], "open path")



def witness(data):
    """Check the entire claimed worst-case word independently of the DFS."""
    row = data["witness"]
    q, bits = row["initial"], row["local"].copy()
    r, z = row["r"], row["z"]
    states, n, k, rule = data["states"], data["n"], data["k"], data["rule"]
    require(0 <= q < states and len(bits) == len(z) == n and r in BITS, "bad start")
    require(set(bits+z) <= set(BITS) and set(z[:k]) == set(BITS), "bad population")
    require(len(rule) == 4*states and all(type(d) is int and 0 <= d < len(rule) for d in rule),
            "invalid table")
    require(len(row["word"]) == data["maximum"], "witness length")
    for i, g in row["word"]:
        require(0 <= i < n and g in BITS and (i < k or g == 0), "bad query")
        item = rule[4*q+2*bits[i]+g]
        require(item % 2 != z[i] ^ (r*g), "unexpected success")
        q, bits[i] = item//4, item//2 % 2
    require([q, bits] == row["final"], "wrong endpoint")


def audit(dimacs=None, archive=None, regenerate=False):
    raw = (ROOT/"experiments/anonymous-general-extension-checks.json").read_bytes()
    spec = json.loads(raw)
    proofs.manifest(spec, ["four-body/sign-0", "four-body/sign-1"])
    with gzip.open(ROOT/"results/anonymous-general-extension.json.gz") as src:
        data = json.load(src)["result"]
    require(sha256(raw).hexdigest() == data["checks"], "changed manifest")
    require(len(set(scenarios())) == data["worlds"] == 18, "population count")
    if dimacs:
        dimacs.mkdir(parents=True, exist_ok=True)
    for sign in BITS:
        if dimacs:
            with (dimacs/f"sign-{sign}.cnf").open("wb") as out:
                actual = independent(sign, out)
        else:
            actual = independent(sign)
        require(actual == data["formulas"][sign] == spec["cases"][sign]["formula"],
                "formula disagreement")
    require(small_orbits() == data["small"], "different small-table orbits")
    cases = [(5, 3, 3, 10), (6, 4, 3, 10), (6, 4, 4, 18)]
    for item, expected in zip(data["positive"], cases, strict=True):
        require((item["states"], item["n"], item["k"], item["maximum"]) == expected, "control")
        witness(item)
        require(indexed(item["rule"], item["n"], item["k"]) == item["maximum"], "indexed cost")
    loop(data["positive"][0]["rule"], data["extra"]["cycle"])
    require(audit_anonymous_order.audit() == spec["four_state"], "four-state premise")
    print("Verified the four-state LRAT proof, both five-state formulas, orbits and controls.")
    if archive is not None or regenerate:
        proofs.replay(spec["cases"], independent, archive, regenerate)
    else:
        print("Five-state refutations were not replayed. Use --archive DIR or --regenerate.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dimacs", type=Path, help="write both independent formulas to this directory")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="directory containing the offline proof branch")
    source.add_argument("--regenerate", action="store_true", help="solve and verify fresh proofs")
    args = parser.parse_args()
    audit(args.dimacs, args.archive, args.regenerate)

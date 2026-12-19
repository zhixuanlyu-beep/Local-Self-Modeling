"""Replay both sides of the trusted history game without importing the project."""
from argparse import ArgumentParser
from functools import cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BITS = (0, 1)


def require(test, message):
    if not test:
        raise ValueError(message)


def indexed(n, k):
    """Use absolute body identities, every label assignment and every initial bit vector."""
    states = [(r, z, x) for r, z, x in product(BITS, range(1 << n), range(1 << n))
              if z % (1 << k) not in (0, (1 << k)-1)]
    position = {s: i for i, s in enumerate(states)}
    moves = {key: {} for key in product(BITS, repeat=4)}
    for i, (r, z, x) in enumerate(states):
        for b in range(n):
            code = (x >> b) & 1
            for g in range(1+(b < k)):
                command = 1-(((z >> b) & 1) ^ (r*g))
                for flip in BITS:
                    target = x ^ (flip << b)
                    shift = position[r, z, target]-i
                    group = moves[code, g, command, flip]
                    group[shift] = group.get(shift, 0) | (1 << i)

    @cache
    def step(mask, key):
        result = 0
        for shift, valid in moves[key].items():
            selected = valid & mask
            result |= selected << shift if shift >= 0 else selected >> -shift
        return result

    @cache
    def force(mask, count):
        if not count or not mask:
            return bool(mask)
        for code, g in product(BITS, repeat=2):
            for command, flip in product(BITS, (1, 0)):
                if not force(step(mask, (code, g, command, flip)), count-1):
                    break
            else:
                return True
        return False

    initial = (1 << len(states))-1
    cost = next(d-1 for d in range(n+k, 2*n+2) if not force(initial, d))
    force.cache_clear()
    step.cache_clear()
    return cost


def check_policy(proof):
    """Decode the opponent's goal and try both commands and both edits at every node.

    A world is encoded with 10 bytes. The two ordinary counts in each label
    group say how many bodies of each value must exist. Two more counts bound
    the eligible subpopulation, and the fifth is its maximum size required.
    """
    k, n, depth = proof["k"], proof["n"], proof["depth"]
    require(depth == n+min(n, 2*k)-int(n == 2*k), "depth")
    exceptions = set(map(bytes, proof["exceptions"]))
    require(len(exceptions) == len(proof["exceptions"]), "repeated policy entry")
    reached = set()

    @cache
    def facts(row):
        size = row[0]+row[1]+row[5]+row[6]
        eligible = max(1, row[4])+max(1, row[9])
        return size, size <= n and eligible <= k

    @cache
    def transitions(row, g):
        targets = []
        for z in BITS:
            loc = 5*z
            # Keep the local value. Presence in the requested bin is compulsory.
            stayed = bytearray(row)
            stayed[loc] = max(stayed[loc], 1)
            stayed[loc+2] = max(stayed[loc+2], g)
            stayed[loc+4] = max(stayed[loc+4], stayed[loc+2]+stayed[loc+3])
            targets.append(bytes(stayed))
            # Flip. Reorient the code in *both* classes about the new request value.
            moved = bytearray(row)
            for i in (0, 2, 5, 7):
                moved[i], moved[i+1] = row[i+1], row[i]
            moved[loc] += 1
            moved[loc+2] += g
            for j in (loc+1, loc+3):
                if moved[j]:
                    moved[j] -= 1
            moved[loc+4] = max(moved[loc+4], moved[loc+2]+moved[loc+3])
            targets.append(bytes(moved))
        return targets

    @cache
    def reverse(row):
        return row[5:]+row[:5]

    pending = [(depth, bytes(10), bytes(10))]
    while pending:
        left, a, b = pending.pop()
        x, fit0 = facts(a)
        y, fit1 = facts(b)
        if (fit0 and x+left <= n) or (fit1 and y+left <= n):
            continue
        require(left > 0 and fit0 and fit1, "no consistent assignment remains")
        u, v = reverse(a), reverse(b)
        pair = min(a+b, b+a, u+v, v+u)
        code = bytes((left,))+pair
        if code in reached:
            continue
        reached.add(code)
        ordinary = int(x > 0 and (a[0]+b[0] == 0 or a[5]+b[5] == 0))
        if code in exceptions:
            exceptions.remove(code)
            ordinary = 1-ordinary
        copy = transitions(a, ordinary)
        invert = transitions(b, ordinary)
        for action in range(4):
            pending.append((left-1, copy[action], invert[action ^ (2*ordinary)]))
    require(not exceptions and len(reached) == proof["nodes"], "missing or redundant decisions")
    transitions.cache_clear()
    facts.cache_clear()
    reverse.cache_clear()
    return len(reached)


def check_alternating(record):
    n, z, r = record["n"], record["z"], record["relation"]
    q, values = record["initial"], record["local"][:]
    require(len(values) == len(z) == n and set(z) == set(BITS), "initial assignment")
    require(len(record["word"]) == 2*n, "number of questions")
    last = changes = 0
    for j, (b, goal) in enumerate(record["word"]):
        require(0 <= b < n and goal == j % 2, "alternation")
        q, rest = divmod(record["rule"][4*q+2*values[b]+goal], 4)
        values[b], a = divmod(rest, 2)
        actual = z[b] ^ (goal*r)
        require(a != actual, "success in mistake sequence")
        changes += int(j > 0 and last != actual)
        last = actual
    require(changes == record["changes"], "word statistic")


def audit(report, large):
    raw = (ROOT/"experiments/anonymous-tree.json").read_bytes()
    data = report["result"]
    require(report["study"] == "anonymous-tree" and report["protocol"] == json.loads(raw)
            and report["sha256"] == sha256(raw).hexdigest(), "wrong study")
    for name in ("anonymous-history-law", "anonymous-credit"):
        extra = (ROOT/"experiments"/(name+".json")).read_bytes()
        require(data["protocols"][name] == sha256(extra).hexdigest(), "wrong follow-up")
    for record in data["alternating"]:
        check_alternating(record)
    for n, k, _, result in data["exact"]:
        require(result == n+min(n, 2*k)-int(n == 2*k), "game value")
        if n <= 5:
            require(result == indexed(n, k), "indexed adversary")
    for n, k, _, value in data["blind"]:
        require(value == n+min(n, 2*k), "orientation-only control")
    for record in data["policy"]:
        n, k = record["n"], record["k"]
        rows = record["cells"]
        require(len(rows) == (k-1)*(n-k+1)*2, "missing starts")
        require(max(row[3] for row in rows) == n+min(n, 2*k)-int(n == 2*k), "upper bound")
    require([(p["n"], p["k"]) for p in data["strategies"]] ==
            [(n, k) for k in range(2, 9) for n in range(2*k-2, 2*k+2)], "lower panel")
    total = 0
    for proof in data["strategies"]:
        if large or proof["k"] <= 5:
            total += check_policy(proof)
    print(f"Verified {total:,} adversary decisions and all four replies at each.")
    print("Indexed worlds independently matched all ten games through n=5.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--large", action="store_true", help="also visit all nodes for k=6,7,8")
    parser.add_argument("--archive", type=Path, default=ROOT/"results/anonymous-tree.json.gz")
    args = parser.parse_args()
    with gzip.open(args.archive) as handle:
        audit(json.load(handle), args.large)

"""Replay the simulation using indexed bits and original-rule moves only."""
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path
import gzip
import json

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def population(n, e, v):
    initial = v
    z, x = [], []
    for i in range(e-1, -1, -1):
        x.append(initial)
        z.append(1-initial)
        initial = 1-initial
    z.reverse()
    x.reverse()
    initial = v
    for i in range(e, n):
        x.append(initial)
        z.append(initial)
        initial = 1-initial
    return tuple(z), tuple(x)


def audit_identities(rows):
    checks = 0
    for n, row in zip(range(2, 65), rows, strict=True):
        maxima, total = [], 0
        for v in (0, 1):
            maximum = 0
            for e in range(n+1):
                z, x = population(n, e, v)
                maximum = max(maximum, sum(x))
                require(all(z[i] != z[i-1] for i in range(1, n)), "alternation")
                for i, b, r, g in product((e-1, e), range(2), range(2), range(2)):
                    if not 0 <= i < n:
                        continue
                    a = 1 ^ z[i] ^ (g*r)
                    require(x[i] == v and a ^ v ^ (g*r) == int(i == e), "read")
                    after = x[:i]+(b,)+x[i+1:]
                    distance = sum(c != d for c, d in zip(after, z))
                    require(population(n, distance, b) == (z, after), "write")
                    total += 1
            maxima.append(maximum)
        require(maxima == [n//2, n//2+1], "initial fault budget")
        require(row == dict(n=n, ones=maxima, checks=total), "identity summary")
        checks += total
    return checks


def original(rule, k, z, r, q, bits):
    """All possible initial states with fixed labels. A cycle violates finiteness."""
    visiting = set()

    @cache
    def depth(state, x):
        require((state, x) not in visiting, "original cycle")
        visiting.add((state, x))
        best = 0
        for i, m in enumerate(x):
            for g in range(1+int(i < k)):
                digit = rule[state*4+m*2+g]
                if digit & 1 != z[i] ^ (r*g):
                    after = x[:i]+((digit >> 1) & 1,)+x[i+1:]
                    best = max(best, 1+depth(digit >> 2, after))
        visiting.remove((state, x))
        return best

    costs = [depth(s, x) for s, x in product(q, bits)]
    depth.cache_clear()
    return costs


def compare(records):
    drops, worst = Counter(), Counter()
    paths = 0
    for spec in records:
        rule = spec["rule"]
        largest = 0
        for r in (0, 1):
            costs = original(rule, 2, (0, 1), r, range(3), product(range(2), repeat=2))
            require(spec["costs"][r] == max(costs), "source maximum")

            @cache
            def boundary(q, v, e):
                # Work only with the source table on actual sorted local bits.
                z, x = population(2, e, v)
                best, words = 0, 1
                for g in (0, 1):
                    digit = rule[4*q+2*v+g]
                    for i in (e-1, e):
                        if not 0 <= i < 2 or digit & 1 == z[i] ^ (r*g):
                            continue
                        require(x[i] == v, "wrong virtual input")
                        b = (digit >> 1) & 1
                        y = x[:i]+(b,)+x[i+1:]
                        new_e = sum(c != d for c, d in zip(z, y))
                        require(population(2, new_e, b) == (z, y), "virtual state")
                        length, count = boundary(digit >> 2, b, new_e)
                        best, words = max(best, 1+length), words+count
                return best, words

            for q, v, e in product(range(3), range(2), range(3)):
                z, x = population(2, e, v)
                index = 4*q + 2*x[z.index(0)]+x[z.index(1)]
                peak, count = boundary(q, v, e)
                require(peak <= costs[index], "domination")
                drops[costs[index]-peak] += 1
                largest = max(largest, peak)
                paths += count
            boundary.cache_clear()
        worst[max(spec["costs"]), largest] += 1
    return dict(tables=len(records), starts=sum(drops.values()), paths=paths,
                drops=[list(row) for row in sorted(drops.items())],
                worst=[[x, y, count] for (x, y), count in sorted(worst.items())])


def check_trusted(n, record):
    z, x = record["z"], record["local"].copy()
    require(len(x) == len(z) == n and sum(x) <= n//2 and set(z) == {0, 1},
            "trusted population")
    q, r = record["q"], record["r"]
    require(q == 0 and r in (0, 1) and len(record["word"]) == 2*n, "trusted length")
    for j, code in enumerate(record["word"]):
        i, g = divmod(code, 2)
        require(0 <= i < n and g == j % 2, "trusted access")
        pred = x[i] ^ (g if q > n else 0)
        require(pred != z[i] ^ (r*g), "trusted success")
        x[i] ^= 1 ^ (g if q == n else 0)
        q = min(n+1, q+1)
    require([q, x] == record["final"], "trusted endpoint")


def restricted(row):
    rule, slots = row["rule"], row["slots"]
    require(len(rule) == len(slots) == 200 and all(0 <= d < 200 for d in rule),
            "source table")
    for i, digit in enumerate(rule):
        p, g = divmod(i, 2)
        v, a, b = p & 1, digit & 1, (digit >> 1) & 1
        dest = (digit >> 2)*2+b
        require(slots[2*p+g] == 4*dest+2*(b != v)+(a != v), "transfer")
    costs = [0]*6
    for z, r in product(product(range(2), repeat=4), range(2)):
        if z[0] == z[1]:
            continue
        result = original(rule, 2, z, r, (0,), product(range(2), repeat=4))
        j = z[2:].count(0)*2+r
        costs[j] = max(costs[j], max(result))
    require(row["costs"] == costs and max(costs) == 7, "partial costs")
    p, x, z = row["p"], list(row["local"]), row["z"]
    require(p == 0 and z[:2] in ([1, 0], [0, 1]) and row["loop"], "partial start")
    for part in ("prefix", "loop"):
        for code in row[part]:
            i, g = divmod(code, 2)
            require(0 <= i < 4 and (i < 2 or g == 0), "illegal goal")
            digit = slots[2*p+g]
            require((x[i] ^ (digit & 1)) != z[i] ^ (g*row["r"]), "success")
            x[i] ^= (digit >> 1) & 1
            p = digit >> 2
        require([p, x] == row["pivot"], "partial loop")


def audit():
    name = "anonymous-simulation"
    source = ROOT/"results/anonymous-exact.json.gz"
    raw = (ROOT/f"experiments/{name}.json").read_bytes()
    archive = json.loads(gzip.decompress((ROOT/f"results/{name}.json.gz").read_bytes()))
    require(archive["sha256"] == sha256(raw).hexdigest() and archive["protocol"] == json.loads(raw),
            "protocol")
    result = archive["result"]
    require(result["source"] == sha256(source.read_bytes()).hexdigest(), "source")
    records = json.loads(gzip.decompress(source.read_bytes()))["result"]["scan"]["survivors"]
    require(len(records) == 4872, "source count")
    stats = compare(records)
    require(result["comparison"] == stats, "simulation statistics")
    for n, row in zip(range(2, 65), result["trusted"], strict=True):
        check_trusted(n, row)
    total = audit_identities(result["identity"])
    restricted(result["restricted"])
    print(f"Verified {total:,} transitions, {stats['starts']:,} starts, "
          f"{stats['paths']:,} goal strings, 63 trusted witnesses and one failure cycle.")


if __name__ == "__main__":
    audit()

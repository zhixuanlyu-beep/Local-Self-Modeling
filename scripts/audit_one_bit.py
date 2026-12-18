"""Check the one-bit learner using literal paths and symmetry of identical bodies."""
from argparse import ArgumentParser
from collections import deque
from functools import lru_cache
from hashlib import sha256
import gzip
from itertools import product
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def table(flags, auxiliary):
    rule = []
    for f, g, m, a in product((0, 1), repeat=4):
        position = f*4+2*m+a
        if g:
            edit = auxiliary // (8**position) % 8
        else:
            edit = (1 if m == a else 2) + 4*(flags // 2**position % 2)
        require(edit != 0, "self-loop")
        rule.append(edit)
    return tuple(rule)


def bits(s, count):
    return tuple(s // 2**j % 2 for j in range(count))


def number(row):
    return sum(bit*2**j for j, bit in enumerate(row))


def event(core, m, g, target, rule):
    address = 2+2*m+g
    a = core[address]
    if a == target:
        return None
    e = rule[8*core[6]+4*g+2*m+a]
    new = list(core)
    new[address] ^= (e >> 1) & 1
    new[6] ^= e >> 2
    return tuple(new), m ^ (e & 1)


@lru_cache(maxsize=1024)
def core_tables(rule, r):
    transitions = []
    for s in range(128):
        old = bits(s, 7)
        row = {}
        for i, (b, g) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
            change = event(old, old[b], g, b ^ (r*g), rule)
            if change:
                after, m = change
                new = list(after)
                new[b] = m
                row[i] = number(new)
        transitions.append(row)
    return transitions


def rank(edges):
    """Maximum height by eliminating sinks, or None if vertices remain."""
    remaining = {s: len(row) for s, row in edges.items()}
    parents = {s: [] for s in edges}
    for s, row in edges.items():
        for t in row:
            parents[t].append(s)
    q = deque(s for s, d in remaining.items() if d == 0)
    heights = dict.fromkeys(edges, 0)
    while q:
        t = q.popleft()
        for s in parents[t]:
            remaining[s] -= 1
            heights[s] = max(heights[s], heights[t]+1)
            if not remaining[s]:
                q.append(s)
    return None if any(remaining.values()) else max(heights.values())


def check_lower(item):
    rule = table(item["flags"], item["auxiliary"])
    for r in (0, 1):
        t = core_tables(rule, r)
        actual = rank({s: list(row.values()) for s, row in enumerate(t)})
        require(actual == item["heights"][r] and actual is not None, "core path cost")
    example = item["witness"]
    transitions = core_tables(rule, example["relation"])
    s = example["initial"]
    for label in example["prefix"]:
        s = transitions[s][label]
    require(s == example["pivot"], "prefix")
    m = example["old_code"]
    # A new, previously untouched body is initially coded opposite to its class.
    after, updated = event(bits(s, 7), m, 0, 1-m, rule)
    require(updated == 1-m, "fresh body not repaired")
    s = number(after)
    for label in example["loop"]:
        s = transitions[s][label]
    require(s == example["pivot"], "no return to pivot")
    for label in example["suffix"]:
        s = transitions[s][label]
    require(len(example["loop"])+1 == item["repeat"] == 10, "increment")
    require(len(example["prefix"])+len(example["suffix"]) == item["base"] >= 18,
            "baseline")


def check_upper(rule, r, values):
    require(len(values) == 128 and max(values) == 18 and min(values) >= 0, "potential range")
    for s, moves in enumerate(core_tables(rule, r)):
        require(all(values[s] > values[t] for t in moves.values()), "anchor descent")
        for m, z in product(range(2), repeat=2):
            output = event(bits(s, 7), m, 0, z, rule)
            if output:
                after, new = output
                require(values[s]+10*(m != z) > values[number(after)]+10*(new != z),
                        "reference-only descent")


def finite(rule, r, counts):
    """Additional bodies of a fixed class are interchangeable. Count their one bits."""
    extent = tuple(range(k+1) for k in counts)
    graph = {}
    for s, row in enumerate(core_tables(rule, r)):
        for ones in product(*extent):
            states = [(t, ones) for t in row.values()]
            for z, m in product((0, 1), repeat=2):
                if (ones[z] if m else counts[z]-ones[z]) == 0:
                    continue
                result = event(bits(s, 7), m, 0, z, rule)
                if result:
                    after, updated = result
                    new = list(ones)
                    new[z] += updated-m
                    states.append((number(after), tuple(new)))
            graph[s, ones] = states
    return rank(graph)


def strike_ranks(n, zero, r, threshold):
    """All n bodies here are representatives. Quotient by class-preserving permutations."""
    counts = (zero, n-zero)
    graph = {}
    for guess, count, decoder in product((0, 1), range(threshold), product(range(2), repeat=4)):
        for ones in product(range(zero+1), range(n-zero+1)):
            moves = set()
            for b, g, m in product((0, 1), repeat=3):
                if not (ones[b] if m else counts[b]-ones[b]):
                    continue
                target = b ^ (r*g)
                if decoder[2*m+g] == target:
                    continue
                repair = m != (target ^ (g*guess))
                switch = repair and g and count+1 == threshold
                if repair and not switch:
                    updated = list(ones)
                    updated[b] += 1-2*m
                    moves.add((guess, count+g, decoder, tuple(updated)))
                else:
                    change = list(decoder)
                    change[2*m+g] = target
                    moves.add((1-guess if switch else guess, 0 if switch else count,
                               tuple(change), ones))
            graph[guess, count, decoder, ones] = moves
    return rank(graph)


def strike_trace(row):
    n, zero, r, limit = (row[key] for key in ("k", "zeros", "relation", "threshold"))
    size = 1 << (n+4)
    control, cells = divmod(row["initial"], size)
    guess, counter = divmod(control, limit)
    body = list(bits(cells, n+4))
    path = row.get("path", row.get("cycle"))
    for i in path:
        g, b = divmod(i, n)
        target = int(b >= zero) ^ (g*r)
        m = body[b]
        require(body[n+2*m+g] != target, "non-error in trace")
        if m != target ^ (g*guess):
            counter += g
            if counter < limit:
                body[b] = 1-m
                continue
            counter, guess = 0, 1-guess
        body[n+2*m+g] = target
    end = number(body)+size*(limit*guess+counter)
    if "cycle" in row:
        require(path and end == row["initial"], "cycle mismatch")
    else:
        require(end == row["final"] and len(path) == row["maximum"], "strike maximum")


def compiled_scan(result):
    """Scan all nonzero auxiliary tables on the full 128-state graphs."""
    with TemporaryDirectory() as directory:
        binary = Path(directory)/"scan"
        subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-O3", "-pedantic",
                        ROOT/"scripts/scan_one_bit.cpp", "-o", binary], check=True)
        run = subprocess.run([binary], text=True, capture_output=True, check=True)
    counts = [list(map(int, line.split())) for line in run.stderr.splitlines()]
    require(counts == [[f, c, len(ids)] for f, c, ids in result["scan"]], "compiled counts")
    full = [list(map(int, line.split())) for line in run.stdout.splitlines()]
    expected = [[row["flags"], row["auxiliary"], *row["heights"]] for row in result["rules"]
                if not (row["flags"] & 0x66)]
    require(full == expected, "compiled table identities")


def audit(report, exhaustive):
    result = report["result"]
    expected = dict(result["protocols"])
    expected["one-bit-repair.json"] = report["sha256"]
    for name, digest in expected.items():
        require(sha256((ROOT/"experiments"/name).read_bytes()).hexdigest() == digest,
                "protocol drift")
    if exhaustive:
        compiled_scan(result)
    ids = [(f+d, a) for f, _, identifiers in result["scan"]
           for a in identifiers for d in range(256) if not d & 0x99]
    require(len(ids) == 320 and ids == [(obj["flags"], obj["auxiliary"])
                                      for obj in result["rules"]], "survivor list")
    for row in result["rules"]:
        check_lower(row)
    winner = table(1, 14266998)
    require(tuple(result["winner"]) == winner, "selected table")
    for r in (0, 1):
        check_upper(winner, r, result["potential"][r])
    for n, runs in zip(range(2, 9), result["finite"], strict=True):
        actual = [[finite(winner, r, (k, n-2-k)) for r in (0, 1)] for k in range(n-1)]
        require(actual == runs and max(map(max, actual)) == 10*n-2, "size check")
    scope = [(k, z, r, t) for k in range(2, 9) for z in range(1, k)
             for r in (0, 1) for t in (k-1, k)]
    for key, row in zip(scope, result["representatives"], strict=True):
        require(key == tuple(row[k] for k in ("k", "zeros", "relation", "threshold")),
                "representative order")
        require(strike_ranks(*key) == row["maximum"], "compressed count disagrees")
        strike_trace(row)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT/"results/one-bit-repair.json.gz")
    parser.add_argument("--exhaustive", action="store_true", help="also run the C++17 scanner")
    args = parser.parse_args()
    with gzip.open(args.archive) as stream:
        audit(json.load(stream), args.exhaustive)
    print("Verified 320 lower certificates, 256 heights and 112 representative-count graphs")

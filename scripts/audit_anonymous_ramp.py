"""Read the archived controller family using only the standard library.

Use mismatch counts to check every possible start, then interpret body and
goal words with explicit local bits. Implement the stated rule independently.
"""
from hashlib import sha256
from pathlib import Path
import gzip
import json

ROOT = Path(__file__).resolve().parents[1]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def table_for(k, controlled):
    """Each entry is (orientation, flip, next). Add nodes in S,G,H,C,D order."""
    rules = [((0, 1, 1), (0, 0, 3)), ((1, 0, 0), (1, 0, 0)), ((1, 1, 1), (1, 1, 2))]
    for j in range(k-2):
        next_c = 2 if j+1 == k-2 else j+4
        forward = (1, 1, next_c)
        retreat = (0, 1, 0 if not j else k+j)
        rules.append((retreat if j < controlled else forward, forward))
    for j in range(1, controlled):
        if j == 1:
            rules.append(((0, 1, k+1), (0, 1, 0)))
        else:
            rules.append(((0, 1, k+j-1),)*2)
    return rules


def longest(rules, k, r):
    """Remove sources in increasing order of maximum incoming error count."""
    length = (k+1)*len(rules)
    parents = [0]*length
    outgoing = []
    for q, row in enumerate(rules):
        for e in range(k+1):
            edges = []
            for g, (d, f, after) in enumerate(row):
                # If d equals r*g, only an incorrect local encoding fails.
                correct_encoding = d != r*g
                if (k-e if correct_encoding else e):
                    x = e+f if correct_encoding else e-f
                    child = after*(k+1)+x
                    parents[child] += 1
                    edges.append(child)
            outgoing.append(edges)
    order = [s for s in range(length) if not parents[s]]
    distance = [0]*length
    for s in order:
        for child in outgoing[s]:
            distance[child] = max(distance[child], distance[s]+1)
            parents[child] -= 1
            if parents[child] == 0:
                order.append(child)
    require(len(order) == length, "cycle in upper family")
    return max(distance)


def check_word(rules, k, r, w, extra=False, repeat=False):
    q, m = w["q"], w["local"][:]
    n = k+int(extra)
    require(w["r"] == r and len(m) == n and set(m) <= {0, 1}, "initial local")
    require(0 <= q < len(rules) and w["word"], "initial state or empty word")
    touched = set()
    for x in w["word"]:
        i, g = divmod(x, 2)
        require(0 <= i < n and (i < k or g == 0), "body access")
        d, f, q = rules[q][g]
        require(m[i] ^ d != int(i != 0) ^ (r*g), "successful trial")
        m[i] ^= f
        touched.add(i)
    require([q, m] == w["final"], "terminal state")
    if repeat:
        require([q, m] == [w["q"], w["local"]], "open orbit")
    if extra:
        require(k in touched, "spare body unused")
    return len(w["word"])


def expected(k, r):
    """Independent sum of successive costs at S, plus the largest entrance cost."""
    a = (k+1)//2
    if not r:
        return k+sum(2*min(a, k+1-j) for j in range(1, k))
    return k-1+2+1+sum(2*j if j < a else k+1 for j in range(1, k))


def audit():
    with gzip.open(ROOT/"results/anonymous-ramp.json.gz") as stream:
        data = json.load(stream)
    raw = (ROOT/"experiments/anonymous-ramp.json").read_bytes()
    require(data["sha256"] == sha256(raw).hexdigest() and data["protocol"] == json.loads(raw),
            "protocol")
    result = data["result"]
    checks = (ROOT/"experiments/anonymous-ramp-checks.json").read_bytes()
    require(result["checks"] == sha256(checks).hexdigest(), "checks")
    for k, w in zip((2, 3), result["small"], strict=True):
        rule = w["rule"]
        require(w["n"] == w["k"] == k and len(rule) == 4*((3*k+1)//2), "small size")
        require(all(rule[i] == rule[i ^ 2] ^ 3 for i in range(len(rule))), "small symmetry")
        decode = [(v & 1, v//2 % 2, v//4) for i, v in enumerate(rule) if i % 4 < 2]
        rules = list(zip(decode[::2], decode[1::2], strict=True))
        require(max(longest(rules, k, r) for r in (0, 1)) == w["maximum"], "small table")
    size, attempts = 0, 0
    for k, row in zip(range(4, 129), result["panels"], strict=True):
        a = (k+1)//2
        rules = table_for(k, a)
        require(k == row["k"] and len(rules) == k+a, "size")
        require(row["slots"] == [d+2*f+4*q for pair in rules for d, f, q in pair], "rule")
        for r, word in zip((0, 1), row["maxima"], strict=True):
            length = check_word(rules, k, r, word)
            require(longest(rules, k, r) == length == expected(k, r), "wrong maximum")
            size += (k+1)*len(rules)
            attempts += length
        attempts += check_word(table_for(k, a-1), k, 1, row["early"], repeat=True)
        attempts += check_word(rules, k, 0, row["extra"], extra=True, repeat=True)
    print(f"Verified {size:,} vertices, {attempts:,} physical errors, 250 maxima and 250 cycles.")


if __name__ == "__main__":
    audit()

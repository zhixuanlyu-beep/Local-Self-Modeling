"""Verify physical failure words, the signed cores and the trusted-start scans.

Only reads evidence, with no imports from the learner or synthesis packages.
"""
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import product
from math import gcd
from pathlib import Path
import gzip
import json

ROOT = Path(__file__).resolve().parents[1]


def require(value, message):
    if not value:
        raise ValueError(message)


def read(name):
    with gzip.open(ROOT/f"results/{name}.json.gz") as handle:
        data = json.load(handle)
    raw = (ROOT/f"experiments/{name}.json").read_bytes()
    require(data["protocol"] == json.loads(raw) and data["sha256"] == sha256(raw).hexdigest(),
            "wrong protocol")
    return data["result"]


def physical(table, w, strip):
    n, z, r, q, m = len(table)//4, w["z"], w["r"], w["initial"], w["local"][:]
    require(n and len(table) == 4*n and all(0 <= x < len(table) for x in table), "digits")
    require(len(z) <= max(2, n if strip else 2*n-1) and set(z) == {0, 1}, "population")
    require(len(z) == len(m) and set(m) <= {0, 1} and r in (0, 1) and 0 <= q < n, "initial")
    require(sum(m) <= (0 if strip else n-1), "damage budget")
    if strip:
        require(all(table[i] ^ table[i ^ 2] == 3 for i in range(4*n)), "orientation")
    require(w["cycle"], "empty loop")
    last, rows, levels = 0, [], [0]
    for phase in ("prefix", "cycle"):
        before = q, m[:]
        for i, g in w[phase]:
            require(0 <= i < len(z) and g in (0, 1), "question")
            at = 4*q+2*m[i]+g
            edge = 2*q+g if strip else at
            if not strip and n > 1:
                require(m[i] == last, "disconnected read")
            q, edit = divmod(table[at], 4)
            b, a = divmod(edit, 2)
            require(a != (z[i] ^ (r*g)), "successful question")
            if phase == "cycle":
                rows.append(edge)
                delta = (b ^ z[i])-(m[i] ^ z[i]) if strip else (1-2*z[i])*(b-m[i])
                levels.append(levels[-1]+delta)
            m[i] = last = b
    require(before == (q, m), "cycle did not return to indexed state")
    if n == 1 and not strip:
        require(w["shape"] is None, "one state")
        return
    shape = w["shape"]
    up, down = shape["up"], shape["down"]

    def edge_info(e):
        g = e % 2
        v = table[4*(e//2)+g if strip else e]
        zed = 1 ^ (v % 2) ^ (r*g)
        change = (v//2 % 2)-(0 if strip else e//2 % 2)
        return v//(4 if strip else 2), (1-2*zed)*change

    def check_simple(word):
        nodes = [e//2 for e in word]
        require(word and len(set(nodes)) == len(nodes), "non-simple core")
        require([edge_info(e)[0] for e in word] == nodes[1:]+nodes[:1], "wrong core edges")
        return sum(edge_info(e)[1] for e in word)

    a = check_simple(up)
    h = len({e//2 for e in rows})
    span = max(levels)-min(levels)
    holds = sum(edge_info(e)[1] == 0 for e in set(rows))
    require(set(rows) == set(up+down) and levels[-1] == 0, "period support")
    require([h, span, holds] == [shape[f] for f in ("support", "span", "holds")], "span")
    if down:
        b = -check_simple(down)
        d = gcd(a, b)
        require(a > 0 and b > 0 and (strip or d % 2 == 0), "drift")
        require(len(set(rows)) == h+1, "not a single branch")
        require(len(rows) == (b*len(up)+a*len(down))//d, "period length")
        require(span+holds <= h+1-d, "opposite span")
    else:
        require(a == 0 and 2*span+holds <= h, "zero span")


def two_state():
    """Reachability from q=0. A reachable sink is required for both relations."""
    def survives(t, n, budget):
        for count, r in product(range(1, n), range(2)):
            marks = [0]*(2 << n)

            def check(s):
                if marks[s]:
                    return marks[s] == 2
                marks[s] = 1
                q, x = divmod(s, 1 << n)
                for i in range(n):
                    m = x >> i & 1
                    for g in (0, 1):
                        v = t[4*q+2*m+g]
                        if v % 2 != (int(i < count) ^ (r*g)):
                            x1 = x+((v//2 % 2-m) << i)
                            if not check(((v//4) << n)+x1):
                                return False
                marks[s] = 2
                return True

            if not all(check(x) for x in range(1 << n) if x.bit_count() <= budget):
                return False
        return True

    rows = []
    for r0, s0, s1 in product(range(2), repeat=3):
        options = []
        for q, m, g in product(range(2), repeat=3):
            a = m ^ ((q ^ r0)*g) ^ (s1 if q else s0)
            # A loop at q=m=0 can be forced at once from a blank start.
            options.append([a+2*v for v in range(1 if q == m == 0 else 0, 4)])
        rows.extend(t for t in product(*options) if survives(t, 2, 0))
    for n in (2, 3):
        require(len(rows) == 80 and all(survives(t, n, 0) for t in rows), "blank count")
        require(not any(survives(t, n, 1) for t in rows), "one fault")
        require(not any(all(t[i] ^ t[i ^ 2] == 3 for i in range(8)) for t in rows),
                "orientation restriction")
    return min(sum(v << (3*i) for i, v in enumerate(t)) for t in rows)


def upper(record):
    """Compute the longest path directly in the two mismatch counters."""
    n, k, t = record["n"], record["k"], record["rule"]
    require(len(t) == 4*(k+1), "state count")
    for q, m, g in product(range(k+1), range(2), range(2)):
        entry = t[4*q+2*m+g]
        q1, edit = divmod(entry, 4)
        require(q1 == min(k, q+g) and edit % 2 == (m ^ (int(q == k)*g)), "decoder")
        require(edit//2 == m ^ int(g == 0 or q != k-1), "update")

    @cache
    def worst(q, e, f, r):
        options = [0]
        for g in (0, 1):
            v = t[4*q+g]
            incorrect = 1 ^ (v & 1) ^ (r*g)
            step = (1-2*incorrect)*(v//2 % 2)
            if (e if incorrect else k-e):
                options.append(1+worst(v//4, e+step, f, r))
            if not g and (f if incorrect else n-k-f):
                options.append(1+worst(v//4, e, f+step, r))
        return max(options)

    require(record["costs"] == [[a, c, r, worst(0, k-a, n-k-c, r)]
                                for a, c, r in product(range(1, k), range(n-k+1), range(2))],
            "trusted costs")
    q, m = 0, [0]*n
    for i, g in record["word"]:
        require(0 <= i < n and g in (0, 1) and (i < k or g == 0), "question")
        q, d = divmod(t[4*q+2*m[i]+g], 4)
        m[i], a = divmod(d, 2)
        require(a != (int(i != 0) ^ g), "worst word")
    require(q == k and m == [0]+[1]*(n-1) and len(record["word"]) == n+2*k-2 ==
            max(c[-1] for c in record["costs"]), "sharp bound")
    worst.cache_clear()


def audit():
    values = read("anonymous-walk")
    old = read("anonymous-memory")["counterexamples"]
    survivors = read("anonymous-exact")["scan"]["survivors"]
    for name in ("anonymous-memory", "anonymous-walk-checks", "anonymous-damage-law",
                 "anonymous-blank-strip"):
        raw = (ROOT/f"experiments/{name}.json").read_bytes()
        require(sha256(raw).hexdigest() == values["inputs"][name], "input digest")
    counts, groups, labels = Counter(), Counter(), set()
    for row in values["witnesses"]:
        rule, key, strip = row["rule"], row["name"], row["strip"]
        starts = [w["initial"] for w in row["witnesses"]]
        require(tuple(key) not in labels, "duplicate name")
        labels.add(tuple(key))
        if key[0] == "single":
            require(key[1] == sum(v*4**(3-i) for i, v in enumerate(rule)) and starts == [0],
                    "single-state row")
        if key[0] == "three":
            require(rule == survivors[key[1]]["rule"] and starts == [0, 1, 2], "three states")
        if key[0] == "prior":
            item = old[groups["prior"]]
            require(rule == item["rule"] and key[1:] == item["name"] and
                    starts == [0, len(rule)//4-1], "previous table")
        groups[key[0]] += 1
        for w in row["witnesses"]:
            physical(rule, w, strip)
            counts["orientation" if strip else "general"] += 1
            shape = w["shape"]
            if shape:
                counts["pair" if shape["down"] else "zero"] += 1
                if shape["tie"]:
                    counts[shape["tie"]] += 1
    require(groups == dict(single=256, three=4872, prior=98, budget=8, reuse=8,
                           strikes=8, counter=8, orientation=64, interior=4, **{"early-loop": 8}),
            "domain")
    require(counts == values["counts"] and all(counts[x] > 0 for x in
            ("reuse", "early-loop", "rotate", "self-flip")), "summary or boundary cases")
    first = two_state()
    expected = [[n, kind, b, 80, first] if kind == b == 0 else [n, kind, b, 0, 0]
                for n, kind, b in product((2, 3), range(2), range(3))]
    require(expected+[[3, 2, 0, 0, 0]] == values["damage_scan"], "small scan")
    cases = values["trusted"]
    require([(c["n"], c["k"]) for c in cases] ==
            [(n, k) for k in range(2, 10) for n in range(k, k+3)], "trusted panel")
    for case in cases:
        upper(case)
    print(f"Verified {counts['general']:,} general and {counts['orientation']} orientation "
          f"failure words, the two-state scan and {len(cases)} trusted costs.")


if __name__ == "__main__":
    audit()

"""Independent indexed-body audit, with optional second complete three-state scan."""
from argparse import ArgumentParser
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path
import gzip
import json

if __package__:
    from .audit_anonymous_suffix import check_machine
else:
    from audit_anonymous_suffix import check_machine

ROOT = Path(__file__).resolve().parents[1]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def step(rule, state, n, r, z, query):
    body, goal = divmod(query, 2)
    q, local = divmod(state, 1 << n)
    m = local >> body & 1
    after, out = divmod(rule[4*q+2*m+goal], 4)
    b, a = divmod(out, 2)
    if a == z[body] ^ (goal*r):
        return None
    return (after << n) + local + ((b-m) << body)


def cycle(rule, record, n, k):
    z, r, s = record["z"], record["r"], record["start"]
    require(r in (0, 1) and len(z) == n and set(z[:k]) == set(z) == {0, 1}, "world")
    require(0 <= s < ((len(rule)//4) << n) and record["word"], "cycle origin")
    for question in record["word"]:
        i, g = divmod(question, 2)
        require(0 <= i < n and (i < k or not g), "forbidden question")
        s = step(rule, s, n, r, z, question)
        require(s is not None, "cycle contains a success")
    require(s == record["start"], "cycle open")


def costs(rule):
    @cache
    def depth(r, s, length):
        require(length < 12, "failure cycle with two bodies")
        out = (step(rule, s, 2, r, (0, 1), query) for query in range(4))
        return max((1+depth(r, t, length+1) for t in out if t is not None), default=0)

    result = [max(depth(r, s, 0) for s in range(12)) for r in (0, 1)]
    depth.cache_clear()
    return result


def rescan(sign):
    """Rebuild the *adjacency* graph, looking for paths back to each new edge.

    This code never updates or relies on the transitive closure used by the
    compiled enumerator. Keep both fixed relations in one disjoint graph.
    """
    choices = []
    for q, m, g in product(range(3), range(2), range(2)):
        row = []
        for after, b, a in product(range(3), range(2), range(2)):
            if (after, b) == (q, m):
                continue
            if q < 2 and a != m ^ (q*(g ^ sign)):
                continue
            edges = []
            for r, x, i in product(range(2), range(4), range(2)):
                if x >> i & 1 == m and a != i ^ (r*g):
                    s = 12*r + 4*q+x
                    target = 12*r+4*after+x+((b-m) << i)
                    edges.append((s, 1 << s, 1 << target))
            row.append((4*after+2*b+a, edges))
        choices.append(row)
    sizes, rule, graph, survivors = [0]*13, [0]*12, [0]*24, set()

    def enumerate_rows(j):
        sizes[j] += 1
        if j == 12:
            survivors.add(tuple(rule))
            return
        for digit, edges in choices[j]:
            previous = []
            for s, origin, target in edges:
                reached = target
                pending = reached
                while pending and not (reached & origin):
                    v = pending.bit_length()-1
                    pending ^= 1 << v
                    pending |= graph[v] & ~reached
                    reached |= graph[v]
                if reached & origin:
                    break
                previous.append((s, graph[s]))
                graph[s] |= target
            else:
                rule[j] = digit
                enumerate_rows(j+1)
            for s, old in reversed(previous):
                graph[s] = old

    enumerate_rows(0)
    return [sign, *sizes], survivors


def audit(exhaustive=False):
    with gzip.open(ROOT/"results/anonymous-exact.json.gz") as handle:
        data = json.load(handle)
    directory = ROOT/"experiments"
    raw = (directory/"anonymous-exact.json").read_bytes()
    require(data["protocol"] == json.loads(raw) and data["sha256"] == sha256(raw).hexdigest(),
            "protocol")
    result = data["result"]
    for name in ("anonymous-small-scan", "anonymous-strip", "anonymous-exact-checks"):
        raw = (directory/(name+".json")).read_bytes()
        require(sha256(raw).hexdigest() == result["inputs"][name], "protocol digest")
    checks = json.loads(raw)
    for name in ("formula", "proof"):
        require(checks[name+"_sha256"] == result["order"][name], "order digest")
    scan = result["scan"]
    require(scan["candidates"] == 2*5**8*10**4, "candidate count")
    frequency, seen = Counter(), [set(), set()]
    for record in scan["survivors"]:
        rule = tuple(record["rule"])
        require(len(rule) == 12 and all(0 <= d < 12 for d in rule), "table")
        sign = rule[4] % 2
        for j, d in enumerate(rule):
            q, m, g = j//4, j//2 % 2, j % 2
            require(j//2 != d//2, "self-loop")
            require(q == 2 or d % 2 == m ^ (q*(g ^ sign)), "decoder")
        require(rule not in seen[sign] and costs(rule) == record["costs"], "duplicate or costs")
        seen[sign].add(rule)
        frequency[max(record["costs"])] += 1
        cycle(rule, record["cycle"], 3, 2)
    require([list(item) for item in sorted(frequency.items())] == scan["histogram"], "histogram")
    require(list(map(len, seen)) == [2436, 2436], "survivor count")
    if exhaustive:
        for sign in (0, 1):
            require(rescan(sign) == (scan["prefixes"][sign], seen[sign]), "scan mismatch")
    total = 0
    for item, spec in zip(result["extension"], checks["candidates"], strict=True):
        rule, k = item["rule"], spec["k"]
        if "slots" in spec:
            expected = [spec["slots"][2*q+g] ^ (3*m)
                        for q, m, g in product(range(len(spec["slots"])//2), range(2), range(2))]
        else:
            expected = spec["rule"]
        require(rule == expected, "wrong candidate")
        for n, case in zip(range(k, k+4), item["panels"], strict=True):
            require((n, k) == (case["n"], case["k"]), "wrong panel")
            if case["maximum"] is None:
                cycle(rule, case["cycle"], n, k)
            else:
                check_machine(dict(rule=rule, **case))
            total += 1
    print(f"Verified {sum(frequency.values()):,} normalized tables, their cycles and {total} panels.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--exhaustive", action="store_true")
    audit(parser.parse_args().exhaustive)

"""Indexed verification of the frozen policies and all small learner tables."""
from hashlib import sha256
from pathlib import Path
import gzip
import json

if __package__:
    from .audit_anonymous_suffix import refutation, require
else:
    from audit_anonymous_suffix import refutation, require

ROOT = Path(__file__).resolve().parents[1]


def validate_rule(slots, n, k, r, cap):
    """A bit of the integer frontier is a full indexed mismatch assignment."""
    require(len(slots) > 0 and len(slots) % 2 == 0, "table length")
    count = len(slots)//2
    require(all(type(d) is int and 0 <= d < 4*count for d in slots), "table entry")
    all_bits = (1 << (1 << n))-1
    ones = [sum(1 << x for x in range(1 << n) if x & (1 << i)) for i in range(n)]
    reach = [all_bits]*count
    for length in range(cap+1):
        nxt = [0]*count
        for q in range(count):
            for g in (0, 1):
                digit = slots[2*q+g]
                after = reach[digit >> 2]
                if not after:
                    continue
                u = 1 ^ (digit & 1) ^ (g*r)
                for i in range(k if g else n):
                    before = after
                    if digit & 2:
                        before = after << (1 << i) if u else after >> (1 << i)
                    nxt[q] |= before & (ones[i] if u else all_bits ^ ones[i])
        reach = nxt
        if not any(reach):
            return length
    raise ValueError("excessive error count")


def panel_check(slots, n, k, cost, panel):
    require([panel["n"], panel["k"], panel["maximum"]] == [n, k, cost], "population")
    per_relation = [validate_rule(slots, n, k, r, cost) for r in (0, 1)]
    cases = [[a, c, r, per_relation[r]] for a in range(1, k)
             for c in range(n-k+1) for r in (0, 1)]
    require(cases == panel["cases"] and max(per_relation) == cost, "wrong ranks")
    w = panel["witness"]
    q, x, z, r = w["initial"], w["local"].copy(), w["z"], w["r"]
    require(len(x) == len(z) == n and set(z[:k]) == {0, 1} and set(x+z+[r]) <= {0, 1},
            "witness population")
    require(0 <= q < len(slots)//2 and len(w["word"]) == cost, "witness start")
    for i, g in w["word"]:
        require(0 <= i < n and g in range(1+int(i < k)), "witness access")
        digit = slots[2*q+g]
        require(x[i] ^ (digit & 1) != z[i] ^ (r*g), "witness success")
        x[i] ^= (digit >> 1) & 1
        q = digit >> 2
    require(w["final"] == [q, x], "witness end")


def check(proof, record, expected):
    spec = [proof[name] for name in ("orientation", "n", "k", "ceiling", "root")]
    require(spec == expected == record["spec"], "wrong lower claim")
    shortest, longest, worlds = refutation(proof, orientation=proof["orientation"])
    require(shortest == record["shortest"] and longest == record["longest"], "depth")
    n, k = proof["n"], proof["k"]
    expected_worlds = 2*(2**n if proof["orientation"] else (2**k-2)*2**(2*n-k))
    require(worlds == expected_worlds, "indexed worlds")
    counts = [1]
    for _, a, b, c, d in proof["nodes"]:
        counts.append(counts[a]+counts[b]+counts[c]+counts[d])
    require(counts[-1] == record["paths"], "path count")
    return len(proof["nodes"]), counts[-1]


def audit():
    raw = (ROOT/"experiments/anonymous-suffix-scale.json").read_bytes()
    data = json.loads(gzip.decompress((ROOT/"results/anonymous-suffix-scale.json.gz").read_bytes()))
    require(data["protocol"] == json.loads(raw) and data["sha256"] == sha256(raw).hexdigest(),
            "protocol")
    result = data["result"]
    for name in ("orientation-cost", "scale-checks"):
        content = (ROOT/f"experiments/anonymous-{name}.json").read_bytes()
        require(sha256(content).hexdigest() == result["inputs"][name], "inputs")
    manifest = json.loads((ROOT/"experiments/anonymous-scale-checks.json").read_bytes())
    cert = (ROOT/"results/certificates/anonymous-scale.json.gz").read_bytes()
    require(sha256(cert).hexdigest() == manifest["certificate"] == result["certificate"], "digest")
    bundle = json.loads(gzip.decompress(cert))
    size = paths = panels = 0
    for proof, record, spec in zip(bundle["lower"], result["lower"], manifest["lower"], strict=True):
        count, total = check(proof, record, spec)
        size += count
        paths += total
    for rule, entry, spec in zip(bundle["upper"], result["upper"], manifest["upper"], strict=True):
        n, k0, cost, states = spec
        require(entry["spec"] == spec and rule["n"] == n and len(rule["slots"]) == 2*states,
                "learner")
        for k, panel in zip(range(k0, n+1), entry["panels"], strict=True):
            panel_check(rule["slots"], n, k, cost, panel)
            panels += 1
    print(f"Verified {size:,} decision nodes, {paths:,} response paths and "
          f"{panels} indexed controller checks.")


if __name__ == "__main__":
    audit()

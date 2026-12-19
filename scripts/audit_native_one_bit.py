"""Audit the entire flag archive using indexed bits, backwards layers and wrong-write controls.

No local_self_modeling imports. This is a record checker, not an IC reducer.
"""
from argparse import ArgumentParser
from hashlib import sha256
import gzip
from itertools import product
import json
from pathlib import Path

if __package__:
    from .audit_stationary_closure import DIAMOND, QUESTIONS, bad_predecessors, require
else:
    from audit_stationary_closure import DIAMOND, QUESTIONS, bad_predecessors, require

ROOT = Path(__file__).resolve().parents[1]
BINARY = (0, 1)
ALL = tuple(product(range(4), BINARY))
STATES = range(512)
LABELS = [z for z in product(BINARY, repeat=4) if z[0] != z[1]]
COST = [89, 89, 87, 328, 665, 16]


def bits(n):
    return [int(d) for d in format(n, "09b")[::-1]]


def expected(state, body, goal, z, r):
    old = bits(state)
    m = old[body]
    pos = 4+2*m+goal
    a, f = old[pos], old[8]
    failed = int(a != (z ^ r*goal))
    if not failed:
        edits = [0, 0, 0]
    elif goal == 0:
        edits = [int(m == a), int(m != a), int(m == a == f == 0)]
    elif f == m:
        edits = [0, 1, 1]
    else:
        edits = [1, f, 0]
    new = old[:]
    for i, edit in zip((body, pos, 8), edits):
        new[i] ^= edit
    return old + [body//2, body % 2, m, goal, a] + new + [failed] + edits


def match(record, truth):
    return len(record) == 27 and all(type(x) is int and x == y for x, y in zip(record, truth))


def check_rows(rows):
    table = {}
    contexts = set()
    for key, record in zip(product(STATES, range(4), BINARY, BINARY, BINARY), rows, strict=True):
        args, row, lengths = record
        require(args == list(key) and lengths == COST, "domain or steps")
        want = expected(*key)
        require(match(row, want), f"native transition {key}")
        for i in range(27):
            row[i] ^= 1
            require(not match(row, want), "undetected bit edit")
            row[i] ^= 1
        table[key] = row
        contexts.add((row[8], row[11], row[12], row[13], row[23]))
    require(len(contexts) == 32, "absent gate valuation")
    return table


def result(row, arm):
    new = row[14:23]
    if arm == "clamp":
        new[8] = row[8]
    if arm == "new_address" and row[25]:
        b, g = row[9]*2+row[10], row[12]
        new[4:] = row[4:8]+[new[8]]
        new[4+2*new[b]+g] ^= 1
    return int("".join(map(str, new[::-1])), 2)


def verify_cost(panel, arm, rows):
    path = panel[arm]
    t = path["initial"]
    require(t in STATES, "start")
    labels = path.get("cycle", path.get("path"))
    require(labels, "empty path")
    for label in labels:
        require(label in range(6) and rows[t][label][23], "not a mistake")
        t = result(rows[t][label], arm)
    if path["maximum"] is None:
        require(arm != "native" and t == path["initial"], "nonclosing cycle")
        return
    require(t == path["final"] and len(labels) == path["maximum"], "terminal witness")
    # A state is eliminated in round j iff its longest error-only path has length j.
    remaining = set(STATES)
    for depth in range(len(labels)+1):
        earlier = {s for s in remaining if any(
            row[23] and result(row, arm) in remaining for row in rows[s])}
        require(earlier < remaining, "nondecreasing layer")
        remaining = earlier
    require(not remaining, "longer error paths")


def verify_panel(panel, z, r, table):
    require((panel["z"], panel["relation"]) == (list(z), r), "world")
    rows = [[table[s, b, g, z[b], r] for b, g in QUESTIONS] for s in STATES]
    for arm in ("native", "clamp", "new_address"):
        verify_cost(panel, arm, rows)
    good = {s for s in STATES if all(not table[s, b, g, z[b], r][23] for b, g in ALL)}
    sinks = {s for s in STATES if not any(row[23] for row in rows[s])}
    require(sinks == good == set(panel["terminal"]), "held-out transfer")
    incoming = [[] for _ in STATES]
    for s, group in enumerate(rows):
        for i, row in enumerate(group):
            incoming[result(row, "native")].append((s, 1 << i))
    bad = set(STATES)-good
    ranks = [0]*len(STATES)
    for k in range(1, max(panel["coverage"])+1):
        earlier = bad_predecessors(incoming, bad)
        require(earlier < bad, "no block progress")
        for s in bad-earlier:
            ranks[s] = k
        bad = earlier
    require(not bad and ranks == panel["coverage"], "coverage ranks")
    for name in ("blank", "arbitrary"):
        info = panel[name]
        s = info["start"]
        require((s == 0 if name == "blank" else ranks[s] == max(ranks)), "coverage start")
        require(len(info["blocks"]) == ranks[s]-1, "block horizon")
        for block in info["blocks"]:
            require(set(block) == set(range(6)) and len(set(block[:-1])) == 5, "first cut")
            for label in block:
                s = result(rows[s][label], "native")
        require(s == info["end"] and s not in good, "short coverage should fail")


def persistent(data, table):
    modes = ["normal", "live", "shadow", "spoof"]
    require(data["modes"] == modes, "intervention modes")
    for r, case in zip(BINARY, data["persistent"], strict=True):
        z, states = case["z"], case["states"]
        require(case["relation"] == r and tuple(z) in LABELS, "persistent world")
        bound = max(p["native"]["maximum"] for p in data["recovery"] if p["relation"] == r)
        require(len(states) == bound+1 and len(case["labels"]) == bound, "worst path")
        for s, label, target in zip(states[:-1], case["labels"], states[1:]):
            b, g = QUESTIONS[label]
            row = table[s, b, g, z[b], r]
            require(row[23] == 1 and result(row, "native") == target, "persistent update")
        final = bits(states[-1])
        for ((b, g), mode), row in zip(product(ALL, modes), case["deployment"], strict=True):
            m = final[b] ^ int(mode == "live")
            audit = final[b] ^ int(mode == "shadow")
            command = final[4+2*m+g]
            sent = command ^ int(mode == "spoof")
            failed = sent ^ z[b] ^ (r*g)
            require(row == [m, audit, command, sent, failed], "held-out record")
            require(failed == int(mode in ("live", "spoof")), "intervention response")
    case = data["intervention"]
    z, r, traces = case["z"], case["relation"], case["traces"]
    require(len(traces) == 2 and tuple(z) in LABELS and case["base"] in range(256), "flag pair")
    for i, trace in enumerate(traces):
        s = case["base"]+256*i
        for (b, g), row in zip(case["questions"], trace, strict=True):
            require(row == table[s, b, g, z[b], r], "flag trace")
            s = result(row, "native")
    require(len(traces[0]) == 2 and traces[0][0][9:14] == traces[1][0][9:14] and
            traces[0][1][13] != traces[1][1][13], "no delayed effect")


def audit(path):
    with gzip.open(path) as stream:
        report = json.load(stream)
    raw = (ROOT/"experiments/native-one-bit.json").read_bytes()
    require(report["study"] == "native-one-bit" and report["version"] == 1 and
            report["protocol"] == json.loads(raw) and report["sha256"] == sha256(raw).hexdigest(),
            "wrong protocol")
    data = report["result"]
    require(data["diamonds"] == {"cases": 863, "sha256": DIAMOND}, "local commutations")
    require(data["drops"] == {"gg": 4, "ge": 1, "ee": 2}, "descent")
    require(data["resources"] == [[COST, 16384]], "reduction resources")
    raw = json.dumps(data["rows"], separators=(",", ":")).encode()
    require(sha256(raw).hexdigest() == data["row_digest"], "row digest")
    table = check_rows(data["rows"])
    for (z, r), panel in zip(product(LABELS, BINARY), data["recovery"], strict=True):
        verify_panel(panel, z, r, table)
    require(max(p["native"]["maximum"] for p in data["recovery"]) == 38, "worst cost")
    persistent(data, table)
    print(f"Verified {len(table)} native records, {16*512} coverage ranks and both interventions.")
    print(f"Rejected {27*len(table)} individual bit mutations.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT/"results/native-one-bit.json.gz")
    audit(parser.parse_args().archive)

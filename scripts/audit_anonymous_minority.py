"""Stand-alone trusted minority audit, using only the Python standard library."""
from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path
import gzip
import json

ROOT = Path(__file__).resolve().parents[1]
BITS = (0, 1)
ANSWERS = tuple(product(BITS, repeat=2))


def need(ok, why):
    if not ok:
        raise ValueError(why)


def slide(interval, s, change):
    lo, hi = interval
    return min(lo, s)-s*change, max(hi, s)-s*change


def size(interval):
    return interval[1]-interval[0]


def indexed(n, k):
    """No representative or peak counts. Read danger directly from possible worlds."""
    width = 1 << n
    roots = [0, 0]
    masks = {key: {} for key in product(BITS, repeat=4)}
    for r, labels, local in product(BITS, range(width), range(width)):
        if labels % (1 << k) in (0, (1 << k)-1):
            continue
        bit = 1 << ((r*width+labels)*width+local)
        roots[r] |= bit
        for i in range(n):
            m = (local >> i) & 1
            for g, b in product(range(1+(i < k)), BITS):
                a = 1 ^ ((labels >> i) & 1) ^ (r*g)
                updates = masks[m, g, a, b]
                shift = (b-m) << i
                updates[shift] = updates.get(shift, 0) | bit

    @cache
    def move(pool, m, g, a, b):
        out = 0
        for offset, valid in masks[m, g, a, b].items():
            out |= ((pool & valid) >> -offset if offset < 0 else (pool & valid) << offset)
        return out

    @cache
    def walk(t, v, x, y, pool, more, done):
        need(pool, "empty set of numbered worlds")
        if t == n+2*k:
            return 1
        g = 0
        if not done:
            if more:
                g = 1
            elif t and (x[0] == y[0] == 0 or x[1] == y[1] == 0):
                g = 1
                for r, other in enumerate((y, x)):
                    if t-size(other) == 2*k-2:
                        a = v ^ r ^ int(x[1] == 0)
                        if not move(pool & roots[r], v, 1, a, v):
                            g = 0
        total = 0
        for a, b in ANSWERS:
            new = move(pool, v, g, a, b)
            if done:
                total += walk(t+1, b, (), (), new, False, True)
                continue
            s = 1 if v != a else -1
            u = slide(x, s, b != v)
            w = slide(y, -s if g else s, b != v)
            lengths = size(u), size(w)
            repeat = (g and not more and ((v == b and max(lengths) == t+1) or
                      (sum(lengths) == t+3 and max(lengths) <= t+4-2*k)))
            for r, (lo, hi) in enumerate((u, w)):
                if max(-lo, hi)+2*k <= t+1 and new & roots[r]:
                    total += walk(t+1, b, (), (), new & roots[r], False, True)
                    break
            else:
                total += walk(t+1, b, u, w, new, bool(repeat), False)
        return total

    paths = sum(walk(0, m, (0, 0), (0, 0), sum(roots), False, False) for m in BITS)
    need(paths == 2*4**(n+2*k), "missing answers")
    walk.cache_clear()
    move.cache_clear()
    return paths


# Axes store signed distances and marked bodies to the left and right of
# the vertex. In particular no lower bounds on the total bodies are stored.
EMPTY = ((0, 0), (0, 0, 0), (0, 0, 0))


def shift(world, z, direction, g, flip):
    interval, *cells = world
    l, r, peak = cells[z]
    if direction < 0:
        l, r = r, l
    r = max(g, r)
    if flip:
        r = max(r-1, 0)
        l += g
    if direction < 0:
        l, r = r, l
    cells[z] = (l, r, max(peak, l+r))
    return slide(interval, direction, flip), *cells


def reps(world):
    return max(1, world[1][2])+max(1, world[2][2])


def request(t, k, v, axes, repeat, omit=""):
    x, y = (p[0] for p in axes)
    if repeat:
        return 1
    if not t or (x[0]+y[0] and x[1]+y[1]):
        return 0
    if omit != "guard":
        for axis, other in zip(axes, (y, x)):
            z = v ^ int(x[0] == 0)
            a, b, high = axis[z+1]
            if (size(other) == t-2*k+2 and reps(axis) == k
                    and a+b == max(1, high)):
                return 0
    return 1


def advance(t, k, v, axes, repeat, g, a, b, step=shift, omit=""):
    result = []
    for r, axis in enumerate(axes):
        z = 1 ^ a ^ (g*r)
        result.append(step(axis, z, 1 if z == v else -1, g, v != b))
    sizes = [size(axis[0]) for axis in result]
    flag = ""
    if g and not repeat:
        if v == b and max(sizes) == t+1:
            flag = "early"
        elif omit != "late" and sum(sizes) == t+3 and max(sizes) <= t+4-2*k:
            flag = "late"
    for r, axis in enumerate(result):
        lo, hi = axis[0]
        if (hi-lo <= 2*k+1 and reps(axis) <= k and max(hi, -lo) <= t+1-2*k):
            return tuple(result), flag, r
    return tuple(result), flag, None


def tree(k):
    step = cache(shift)
    front = {(0, (EMPTY, EMPTY), "", 0): 1}
    layers = []
    for t in range(4*k+1):
        nxt = {}
        ends = early = guards = late = 0
        for (v, axes, repeat, expiry), count in front.items():
            x, y = (axis[0] for axis in axes)
            g = request(t, k, v, axes, repeat)
            early += int(repeat == "early")
            guards += int(t > 0 and not g and (x[0]+y[0] == 0 or x[1]+y[1] == 0))
            if repeat == "late":
                expiry = t+3
                late += 1
            for a, b in ANSWERS:
                worlds, more, relation = advance(t, k, v, axes, repeat, g, a, b, step)
                if relation is not None:
                    ends += count
                else:
                    need(not expiry or t+1 < expiry, "late deadline")
                    need(all(size(p[0]) <= 2*k+1 and reps(p) <= k for p in worlds),
                         "one world lost too early")
                    key = b, worlds, more, expiry
                    nxt[key] = nxt.get(key, 0)+count
        layers.append([len(front), ends, early, guards, late])
        front = nxt
        if not front:
            break
    need(not front, "open tree")
    return dict(k=k, layers=layers, paths=sum(row[1] for row in layers))


def schedule(k, events, omit=""):
    axes = EMPTY, EMPTY
    v, more, stop, selected = events[0][0], "", None, None
    for t, (m, g, a, b) in enumerate(events):
        need(v == m and all(x in BITS for x in (m, g, a, b)), "paper history")
        expected = 0 if stop else request(t, k, m, axes, more, omit)
        need(g == expected, "question policy")
        if stop is None:
            axes, more, selected = advance(t, k, m, axes, more, g, a, b, omit=omit)
            if selected is not None:
                stop = t+1
        v = b
    return stop, selected, axes


def control(row):
    k, omit = row["k"], row["omit"]
    need(len(row["events"]) == 4*k+1 and omit in ("late", "guard"), "bad control")
    stop, _, axes = schedule(k, row["events"], omit)
    needs = [[max(2, size(p[0])), reps(p)] for p in axes]
    expected = ([[2*k, k+1], [2*k+2, 2]] if omit == "guard"
                else [[2*k+2, k], [2*k+2, k]])
    need(stop is None and needs == row["needs"] == expected, "control fits a relation")


def terminal(row):
    k, u, v = (row[key] for key in ("k", "u", "v"))
    budget = 2*k
    expected = []

    def visit(x, y, word):
        t = u+v+len(word)
        if word and (max(-x[0], x[1]) <= t-budget or max(-y[0], y[1]) <= t-budget):
            expected.append([word, int(max(-y[0], y[1]) <= t-budget)])
            return
        need(len(word) < 3, "unresolved late case")
        opposite = not word or x[1]+y[1] == 0
        for sign, f in product((-1, 1), BITS):
            nx, ny = slide(x, sign, f), slide(y, -sign if opposite else sign, f)
            if not word and sign > 0 and u == budget-1:
                need(max(-ny[0], ny[1]) <= t+1-budget, "unsafe last mark")
            visit(nx, ny, word+str(1+sign+f))

    visit((-u-1, 0), (-v, 1), "")
    need(row["leaves"] == expected, "terminal cases")


def verify_path(n, k, item, bit, kind):
    need((n, k, bit) == (item["n"], item["k"], item["bit"]), "wrong panel")
    labels, local, r = item["z"], item["local"].copy(), item["r"]
    need(len(labels) == len(local) == n and r in BITS and set(labels[:k]) == set(BITS)
         and set(labels+local) <= set(BITS), "world")
    states = 1+(3*n+k) % 29
    q = [0, (n+k+bit) % (2*k), (n+2*k+bit) % states][kind]
    need(q == item["initial"] and len(item["word"]) == n+2*k, "start or length")
    events = []
    for i, g in item["word"]:
        need(g in BITS and 0 <= i < (k if g else n), "ineligible body")
        m = local[i]
        if kind == 2:
            material = f"align:{states}:{4*q+2*m+g}".encode()
            digit = int(sha256(material).hexdigest()[:16], 16) % (4*states)
            a, b, q = digit % 2, (digit >> 1) % 2, digit >> 2
        else:
            a = m ^ (g*(q//k))
            b = m ^ int(q % k+g != k)
            q = (q+g) % (2*k)
        need(a != labels[i] ^ (g*r), "correct command")
        events.append((m, g, a, b))
        local[i] = b
    need(events[0][0] == bit and q == item["final_shared"] and local == item["final_local"],
         "physical endpoint")
    stop, selected, _ = schedule(k, events)
    need(stop == item["switch"] and stop <= 4*k+1 and selected == r, "wrong switch")


def audit(data):
    plan = (ROOT/"experiments/anonymous-minority.json").read_bytes()
    extra = (ROOT/"experiments/anonymous-minority-checks.json").read_bytes()
    need(data["study"] == "anonymous-minority" and data["sha256"] == sha256(plan).hexdigest()
         and data["protocol"] == json.loads(plan), "unrecognized plan")
    result = data["result"]
    need(result["checks"] == sha256(extra).hexdigest(), "check plan changed")
    need([tree(k) for k in range(2, 6)] == result["trees"], "answer enumeration")
    cases = [[k, u, v] for k in (2, 3, 100)
             for u in (2*k-2, 2*k-1) for v in range(2*k-2, 2*k+1) if max(u, v) >= 2*k-1]
    need([[d["k"], d["u"], d["v"]] for d in result["terminals"]] == cases, "late domain")
    for d in result["terminals"]:
        terminal(d)
    need([(d["k"], d["omit"]) for d in result["controls"]]
         == list(product(range(2, 34), ("guard", "late"))), "missing control")
    for d in result["controls"]:
        control(d)
    sizes = {(n, k) for k in range(2, 26) for n in (2*k+1, 2*k+2, 3*k, 4*k+5)}
    sizes.update([(127, 63), (512, 211), (1025, 512), (4096, 41)])
    need([(d["n"], d["k"]) for d in result["panels"]] == sorted(sizes), "panel")
    for d in result["panels"]:
        for (bit, kind), item in zip(product(BITS, range(3)), d["paths"], strict=True):
            verify_path(d["n"], d["k"], item, bit, kind)
    counts = [indexed(2*k+1, k) for k in (2, 3)]
    print("Verified", sum(counts), "numbered answer paths,", len(cases), "late cases,",
          len(result["controls"]), "counterplays and", 6*len(sizes), "physical runs")


if __name__ == "__main__":
    with gzip.open(ROOT/"results/anonymous-minority.json.gz", "rt") as report:
        audit(json.load(report))

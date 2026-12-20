"""Independent critical-cost replay. Only the standard library is required."""
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path
import gzip
import json

ROOT = Path(__file__).resolve().parents[1]
BITS = (0, 1)
ANSWERS = tuple(product(BITS, repeat=2))


def require(flag, message):
    if not flag:
        raise ValueError(message)


def move(space, sign, flip):
    lo, hi = space
    return min(lo, sign)-flip*sign, max(hi, sign)-flip*sign


def width(space):
    return space[1]-space[0]


def aligned(x, y):
    return x[0] == y[0] == 0 or x[1] == y[1] == 0


def mark(c, sign, g, f):
    l, r, high = c
    if sign > 0:
        r = max(r, g)
        if f:
            r = max(0, r-1)
            l += g
    else:
        l = max(l, g)
        if f:
            l = max(0, l-1)
            r += g
    return l, r, max(high, l+r)


def numbered(n, k):
    """Every possible offset request, including histories outside our strategy."""
    universe = (1 << (1 << n))-1
    guards = {}
    for sign, g, f in product((-1, 1), BITS, BITS):
        out = {}
        for i in range(k if g else n):
            mask = sum(1 << state for state in range(1 << n) if (state >> i) % 2 == (sign < 0))
            shift = sign*f*(1 << i)
            out[shift] = out.get(shift, 0) | mask
        guards[sign, g, f] = out
    todo = [((0, 0), (0, 0, 0), universe)]
    seen = set(todo)
    while todo:
        span, cells, pool = todo.pop()
        for (sign, g, f), shifts in guards.items():
            new = 0
            for delta, mask in shifts.items():
                active = mask & pool
                new |= active >> -delta if delta < 0 else active << delta
            x = move(span, sign, f)
            y = mark(cells, sign, g, f)
            require(bool(new) == (width(x) <= n and y[2] <= k), "offset condition")
            key = (x, y, new)
            if new and key not in seen:
                seen.add(key)
                todo.append(key)
    return len(seen)


def offsets(a):
    empty = ((0, 0), (0, 0, 0))
    front = {(empty, empty): 1}
    layers = []
    for t in range(2*a):
        nxt = Counter()
        ends = 0
        for (x, y), ways in front.items():
            g = int(bool(t) and aligned(x[0], y[0]))
            for s, f in product((-1, 1), BITS):
                axes = []
                for (span, cells), sign in ((x, s), (y, -s if g else s)):
                    child = move(span, sign, f)
                    after = mark(cells, sign, g, f)
                    axes.append((child, after))
                if any(t+1-width(i) >= a and p[2] <= (a+1)//2 for i, p in axes):
                    ends += ways
                else:
                    nxt[tuple(axes)] += ways
        layers.append([len(front), ends])
        front = nxt
        if not front:
            break
    require(not front, "open offset tree")
    return dict(budget=a, layers=layers)


def violation(word):
    if len(word) < 2:
        return 0
    (g, s, f), (h, p, r) = word[-2:]
    if g == h:
        if r and (s == p) == bool(f):
            return 0
        return 4 if g else 1
    if not r:
        return 3 if h else 2
    if len(word) >= 3 and tuple(word[-3]) == (h, 1-p, 1) and f:
        return 6 if h else 5
    return 0


# Each axis has both the actual and the decision interval, plus two triples
# of compulsory representative counts, indexed by label.
BLANK = ((0, 0), (0, 0), (0, 0, 0), (0, 0, 0))


def step(axis, m, z, g, f):
    real, virtual, *cells = axis
    sign = 1 if z == m else -1
    cells[z] = mark(cells[z], sign, g, f)
    return move(real, sign, f), move(virtual, sign, f), *cells


def following(state, letter, transfer=step):
    x, y, m, _ = state
    g, d, f = letter
    z = 1 ^ d ^ m
    return (transfer(x, m, z, g, f), transfer(y, m, z ^ g, g, f), m ^ f,
            bool(g and not f and aligned(x[1], y[1])))


def root(tail, bit):
    here = BLANK, BLANK, bit, False
    for letter in tail:
        here = following(here, letter)
    return (*here[:3], False)


def extra(history):
    """Count required zeros after the short exceptional prefix."""
    if len(history) == 6:
        x, y, *_ = root(history, 0)
        return int(not aligned(x[0], y[0]))
    return int(len(history) == 4 or len(history) == 5)


def tail_goal(kind, h):
    if kind == 6:
        if len(h) == 3:
            return 1
        return 0 if extra(h) else None
    if kind in (2, 3, 4, 5) and len(h) < 4:
        return 0
    return None


def reductions():
    def branch(history, index, route):
        kind = route[-1]
        g = tail_goal(kind, history[index:])
        if g is None:
            yield (tuple(history), tuple(route), index)
            return
        for d, f in ANSWERS:
            word = history+[(g, d, f)]
            new = violation(word)
            if new:
                require(new < kind, "priority did not decrease")
                yield from branch(word, len(word)-(3 if new > 4 else 2), route+[new])
            else:
                yield from branch(word, index, route)

    alphabet = tuple(product(BITS, repeat=3))
    for size in (2, 3):
        for h in product(alphabet, repeat=size):
            kind = violation(h)
            if kind and (kind > 4) == (size == 3):
                yield from branch(list(h), 0, [kind])


def compact(here, t, a):
    x, y, m, more = here
    if t < a+1 or width(x[1])+width(y[1]) != t+2:
        return here
    for side, wanted in ((0, -1), (1, 1)):
        if sorted((x[1][side], y[1][side])) == sorted((0, wanted)):
            adjusted = []
            for real, virtual, *cells in (x, y):
                lo, hi = virtual
                clipped = (0, hi) if not side else (lo, 0)
                require(width(real) <= a and width(clipped) >= 2, "unsafe clipping")
                adjusted.append((real, clipped, *cells))
            return *adjusted, m, False
    return here


def ask(here):
    x, y, _, more = here
    if width(x[1]) == width(y[1]) == 1 and not any(p[2] for z in (x, y) for p in z[2:]):
        return 0
    return int(more or aligned(x[1], y[1]))


def allowed(axis, a):
    return width(axis[0]) <= a and sum(max(p[2], 1) for p in axis[2:]) <= a//2


def finish(state, t, a):
    for r, axis in enumerate(state[:2]):
        lo, hi = axis[1]
        feasible = sum(max(p[2], 1) for p in axis[2:]) <= a//2
        if feasible and hi-lo <= a and max(-lo, hi)+a <= t:
            x, y = axis[0]
            require(allowed(axis, a) and max(-x, y)+a <= t, "true interval was needed")
            return r
    return None


def tree(k, paths):
    a = 2*k
    transfer = cache(step)
    roots = {}
    for history, _, start in paths:
        tail = history[start:]
        roots.setdefault(len(tail), set()).update(root(tail, m) for m in BITS)
    front = Counter()
    layers = []
    for t in range(2, 2*a+1):
        front.update(roots.get(t, set()))
        clips = ends = repeats = 0
        nxt = Counter()
        for original, ways in front.items():
            state = compact(original, t, a)
            clips += int(original != state)
            if finish(state, t, a) is not None:
                ends += ways
                continue
            require(all(allowed(p, a) for p in state[:2]), "no longer feasible")
            repeats += state[-1]
            g = ask(state)
            for d, f in ANSWERS:
                nxt[following(state, (g, d, f), transfer)] += ways
        layers.append([len(front), ends, clips, repeats])
        front = nxt
    require(not front, "unresolved critical tree")
    return dict(k=k, seeds=sum(map(len, roots.values())), layers=layers)


def check_control(d):
    a = 2*d["k"]
    letters, omit = d["letters"], d["omit"]
    require(omit in ("clip", "repeat") and len(letters) == 2*a, "control")
    start = 4 if omit == "clip" else 3
    here = root(letters[:start], 0)
    require(letters[:start] == ([[0, 1, 1], [1, 1, 0], [0, 1, 1], [0, 1, 1]]
            if start == 4 else [[0, 1, 1], [0, 0, 1], [0, 0, 1]]), "control start")
    for t, event in enumerate(letters[start:], start):
        if omit == "repeat":
            here = (*compact(here, t, a)[:3], False)
        require(ask(here) == event[0] and finish(here, t, a) is None, "control policy")
        here = following(here, event)
    needs = [[width(axis[0]), sum(max(1, cell[2]) for cell in axis[2:])] for axis in here[:2]]
    require(d["needs"] == needs and not any(allowed(axis, a) for axis in here[:2]),
            "control remains possible")


def follow_policy(row):
    paper, start, k = row["paper"], row["skipped"], row["k"]
    a = 2*k
    require(len(paper) == start+2*a <= 4*a+12, "paper horizon")
    prefix = []
    for i in range(2*a+1):
        require(paper[i][0] == int(i > 0 and i % 2 == 0), "probe order")
        prefix.append(paper[i])
        kind = violation(prefix)
        if kind:
            break
    else:
        require((start, row["clip"], row["ranks"], row["switch"], row["r"]) ==
                (1, None, [], 2*a, 1 ^ paper[1][1] ^ paper[2][1]), "constant signs")
        return
    ranks = []
    while kind:
        ranks.append(kind)
        cut = len(prefix)-(3 if kind >= 5 else 2)
        while (g := tail_goal(kind, prefix[cut:])) is not None:
            event = paper[len(prefix)]
            require(g == event[0], "reduction question")
            prefix.append(event)
            new = violation(prefix)
            if new:
                require(new < kind, "restart order")
                kind = new
                break
        else:
            break
    require(cut == start and ranks == row["ranks"], "wrong suffix")
    here = root(prefix[start:], row["bit"])
    clip_time = None
    for t in range(len(prefix)-start, 2*a+1):
        state = compact(here, t, a)
        if state != here:
            require(clip_time is None, "double clipping")
            clip_time = t
        r = finish(state, t, a)
        if r is not None:
            require((row["clip"], row["switch"], row["r"]) == (clip_time, t, r)
                    and all(g == 0 for g, _, _ in paper[start+t:]), "wrong finish")
            return
        require(t < 2*a and ask(state) == paper[start+t][0], "alignment questions")
        here = following(state, paper[start+t])
    raise ValueError("missing finish")


def arbitrary(states, index):
    return int(sha256(f"align:{states}:{index}".encode()).hexdigest()[:16], 16) % (4*states)


def verify_path(row, n, k, generic, orient, bit=0):
    require(row["k"] == k and row["n"] == n, "sample dimensions")
    states = 1+7*k % 31

    def letter(q, g, m):
        if generic:
            idx = 2*q+g if orient else 4*q+2*m+g
            code = arbitrary(states, idx)
            ref = 0 if orient else m
            return (code % 2) ^ ref, ((code//2) % 2) ^ ref, code//4
        if orient and n < 2*k:
            return (g if q > n else 0), int(q != n or not g), min(n+1, q+1)
        return (q//k)*g, int(q % k+g != k), (q+g) % (2*k)

    if orient:
        start = (n+k) % states if generic else 0
        require(row["initial"] == start, "trusted start")
    else:
        start = (k+bit) % states if generic else k*bit
        require(start == row["paper_start"] and bit == row["paper_bit"], "paper start")
        q, v = start, bit
        for t, (g, d, f) in enumerate(row["paper"]):
            if t == row["skipped"]:
                require((q, v) == (row["initial"], row["bit"]), "window start")
            require(g in BITS, "paper goal")
            s, change, q = letter(q, g, v)
            require((s, change) == (d, f), "paper edits")
            v ^= change
        require(q == row["final_shared"], "paper endpoint")
        follow_policy(row)
    labels, local, r = row["z"], list(row["local"]), row["r"]
    require(len(labels) == len(local) == n and set(labels+local) <= set(BITS)
            and r in BITS and set(labels[:k]) == set(BITS), "world")
    budget = min(n, 2*k)
    require(len(row["word"]) == n+budget, "window length")
    q = row["initial"]
    axes, stop = [(0, 0), (0, 0)], None
    for t, (i, g) in enumerate(row["word"]):
        require(0 <= i < (k if g else n) and g in BITS, "eligibility")
        v = local[i]
        d, f, q = letter(q, g, v)
        require((d ^ v) != labels[i] ^ (r*g), "correct answer")
        if not orient:
            if not t:
                last = row["bit"]
            require(v == last and row["paper"][row["skipped"]+t] == [g, d, f], "actual read")
            last = v ^ f
        else:
            require(g == int(t > 0 and not stop and aligned(*axes)), "orientation policy")
            axes = [move(x, 2*(d ^ (j*g))-1, f) for j, x in enumerate(axes)]
            if not stop:
                for i0, x in enumerate(axes):
                    if t+1-width(x) >= budget:
                        stop = t+1
                        require(r == i0 and row["switch"] == stop, "orientation switch")
                        break
        local[i] ^= f
    require((not orient or stop) and q == row["final_shared"] and local == row["final_local"],
            "physical endpoint")


def audit(doc):
    raw = (ROOT/"experiments/anonymous-critical.json").read_bytes()
    spec = (ROOT/"experiments/anonymous-critical-checks.json").read_bytes()
    require(doc["study"] == "anonymous-critical" and doc["protocol"] == json.loads(raw)
            and doc["sha256"] == sha256(raw).hexdigest(), "plan")
    data = doc["result"]
    require(data["checks"] == sha256(spec).hexdigest(), "check plan")
    paths = list(reductions())
    expected = sorted(paths)
    actual = sorted((tuple(map(tuple, h["letters"])), tuple(h["ranks"]), h["skipped"])
                    for h in data["reductions"])
    require(expected == actual, "short patterns")
    require(data["trees"] == [tree(k, paths) for k in (2, 3, 4)], "general trees")
    require(data["offsets"] == [offsets(a) for a in range(2, 10)], "offset trees")
    indexed = sum(numbered(n, k) for n in range(2, 8) for k in range(2, n+1))
    require([(d["k"], d["omit"]) for d in data["controls"]]
            == list(product(range(3, 34), ("clip", "repeat"))), "control domain")
    for row in data["controls"]:
        check_control(row)
    require([p["k"] for p in data["panels"]] == [*range(2, 25), 63, 128, 257], "panel")
    runs = 0
    for panel in data["panels"]:
        k = panel["k"]
        domain = product((k, 2*k-1, 2*k, 2*k+1, 3*k), BITS)
        for row, (n, generic) in zip(panel["oriented"], domain, strict=True):
            verify_path(row, n, k, generic, True)
            runs += 1
        for row, (bit, generic) in zip(panel["general"], ANSWERS, strict=True):
            verify_path(row, 2*k, k, generic, False, bit)
            runs += 1
    print("Verified", len(paths), "reductions,", indexed, "numbered offset states,",
          len(data["controls"]), "counterplays and", runs, "physical runs")


if __name__ == "__main__":
    with gzip.open(ROOT/"results/anonymous-critical.json.gz", "rt") as stream:
        audit(json.load(stream))

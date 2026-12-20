"""Replay the trusted lower bound independently of the study implementation."""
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


def check_blocks(rows):
    """Closed-form endpoint bounds, without simulating count updates."""
    domain = set()
    pairs = [(q, j) for q in (1, 2) for j in range(q+1)]
    for (a, x), (b, y) in product(pairs, repeat=2):
        tight = 2*(a+b-1)+(a == x)+(b == y)
        for u in ([1, tight] if x == y == 0 and a == b == 1 else [tight]):
            for s in (1, -1):
                for f in (0, 1):
                    if s > 0 or u > 1 or f:
                        domain.add((a, b, x, y, u, s, 0, f))
                    if s > 0 or u == 1:
                        for v in (1, -1):
                            domain.add((a, b, x, y, u, s, v, f))

    for item in rows:
        a, b = item["q"]
        x, y = item["left"]
        u, moves = item["u"], item["moves"]
        s, f = moves[0][0], moves[-1][1]
        v = moves[1][0] if len(moves) == 2 else 0
        key = a, b, x, y, u, s, v, f
        require(key in domain, "unexpected or duplicate block")
        domain.remove(key)
        require(moves == ([[s, 0], [v, f]] if v else [[s, f]]), "wrong block form")
        double = int(v != 0)
        crossed = v == -s
        outward, inward = s == 1 or crossed, s == -1 or crossed
        inc = int(outward and x == a)
        require(not inc or s > 0, "second question raised a peak")
        # A label touched by a hold and then by the same demand behaves as
        # if only the second update occurred. Opposite demands touch different labels.
        high_ready = ((x+int((v or s) > 0 and f) == a+inc)
                      + (y == b))
        if inward:
            remaining = (max(y-1, 0) if (v or s) < 0 and f else max(y, 1))
            high_ready += int(remaining == b)-int(y == b)
        low_ready = (int(outward and not ((v or s) > 0 and f) and a+inc == 1)
                     + int(inward and (v or s) < 0 and f and b == 1))
        extension = int(inward)
        end = -(v or s)*f
        gain = 1+double-extension
        upper, lower = extension-end, 1+end
        require(item["after"] == [a+inc, b] and gain == item["gain"]
                and item["returns"] == [[upper, high_ready], [lower, low_ready]],
                "wrong endpoint bounds")
        for delta, ready in [(1-int(s < 0), 0), (gain, 0),
                             (gain+upper, high_ready), (gain+lower, low_ready)]:
            require((u+delta == 1 and a+b+inc == 2 and ready == 0)
                    or u+delta >= 2*(a+b+inc-1)+ready, "accounting violation")
    require(not domain, "missing block")


def tree(budget):
    """Use distances and only the representative requirements per label."""
    @cache
    def step(axis, v, g, z, new):
        low, high, *bins = axis
        sign = 1 if v == z else -1
        low, high = max(low, -sign), max(high, sign)
        if v != new:
            low += sign
            high -= sign
        offset = 3*z
        index = offset+v
        bins[index] = max(bins[index], g)
        if v != new:
            bins[index] = max(0, bins[index]-1)
            bins[offset+new] += g
        bins[offset+2] = max(bins[offset+2], bins[offset]+bins[offset+1])
        return low, high, *bins

    root = (0,)*8
    front = {(0, False, root, root): 1}
    layers = []
    for t in range(1, 2*budget+1):
        new_front = {}
        ends = 0
        for (v, repeat, x, y), ways in front.items():
            g = int(repeat or (t > 1 and (x[0]+y[0] == 0 or x[1]+y[1] == 0)))
            for z, write in product((0, 1), repeat=2):
                a, b = step(x, v, g, z, write), step(y, v, g, z ^ g, write)
                w, h = a[0]+a[1], b[0]+b[1]
                for world, width, other in ((a, w, h), (b, h, w)):
                    q = max(1, world[4])+max(1, world[7])
                    credit = t+1-other
                    require(width <= credit and (credit == 1 and q == 2 or 2*q <= credit+2),
                            "violated width or eligibility bound")
                if min(w, h) <= t-budget:
                    selected = a if w <= t-budget else b
                    require(max(1, selected[4])+max(1, selected[7]) <= budget//2+1,
                            "invalid zero finish")
                    ends += ways
                    continue
                again = bool(g and not repeat and v == write and max(w, h) == t)
                key = write, again, a, b
                new_front[key] = new_front.get(key, 0)+ways
        layers.append([len(front), ends])
        front = new_front
        if not front:
            break
    require(not front, "did not finish")
    return dict(budget=budget, layers=layers, paths=sum(end for _, end in layers))


def indexed(n):
    """Bitsets of full indexed worlds, including every continuation after the switch."""
    k = n//2+1
    width = 1 << n
    shifts = {(m, g, a, b): {} for m, g, a, b in product((0, 1), repeat=4)}
    roots = [0, 0]
    for r, z, bits in product(range(2), range(width), range(width)):
        if z % (1 << k) in (0, (1 << k)-1):
            continue
        pos = (r*width+z)*width+bits
        roots[r] |= 1 << pos
        for i in range(n):
            m = (bits >> i) % 2
            for g, b in product(range(1+(i < k)), (0, 1)):
                a = 1 ^ ((z >> i) & 1) ^ (g*r)
                change = (b-m) << i
                data = shifts[m, g, a, b]
                data[change] = data.get(change, 0) | (1 << pos)

    @cache
    def apply(worlds, m, g, a, b):
        out = 0
        for delta, mask in shifts[m, g, a, b].items():
            out |= ((worlds & mask) << delta if delta >= 0
                    else (worlds & mask) >> -delta)
        return out

    @cache
    def walk(t, v, again, x, y, worlds, done):
        require(worlds != 0, "paper question has no physical realization")
        if t == 2*n:
            return 1
        g = int(not done and t > 0 and (again or x[0] == y[0] == 0 or x[1] == y[1] == 0))
        count = 0
        for a, b in product((0, 1), repeat=2):
            updated = apply(worlds, v, g, a, b)
            following = False
            u, w, stop = x, y, done
            if not done:
                updated_axes = []
                for r, (lo, hi) in enumerate((x, y)):
                    s = 1 if a ^ v ^ (r*g) else -1
                    delta = s*int(b != v)
                    updated_axes.append((min(lo, s)-delta, max(hi, s)-delta))
                u, w = updated_axes
                sizes = [hi-lo for lo, hi in updated_axes]
                following = bool(g and not again and b == v and max(sizes) == t+1)
                if min(sizes) <= t+1-n:
                    stop = True
                    updated &= roots[0 if sizes[0] <= t+1-n else 1]
            count += walk(t+1, b, following, u, w, updated, stop)
        return count

    count = sum(walk(0, v, False, (0, 0), (0, 0), sum(roots), False) for v in range(2))
    require(count == 2*4**(2*n), "incomplete indexed tree")
    return count


def schedule(n, k, history, correct=True):
    budget = min(n, 2*k-1)
    low, high, pos = [0, 0], [0, 0], [0, 0]
    switch, selected = None, None
    extra = False
    for t, (m, g, a, b) in enumerate(history):
        aligned = pos == low or pos == high
        require(g == int(switch is None and t > 0 and (aligned or extra)), "goal policy")
        if t:
            require(history[t-1][3] == m, "inconsistent read")
        widths = []
        for r in (0, 1):
            direction = 1 if (a ^ (r*g)) != m else -1
            other = pos[r]+direction
            low[r] = min(low[r], other)
            high[r] = max(high[r], other)
            if m != b:
                pos[r] = other
            widths.append(high[r]-low[r])
        extra = correct and g and aligned and m == b and max(widths) > t
        if switch is None and t+1-min(widths) >= budget:
            switch = t+1
            selected = int(widths[0] > switch-budget)
    return switch, selected, widths


def control(row):
    n = row["n"]
    history = row["events"]
    require(len(history) == 2*n, "wrong negative length")
    _, _, widths = schedule(n, (n+1)//2, history, correct=False)
    require(widths[0] == n+1 and widths[1] == n, "wrong control span")
    # In inversion the first marked hold and all marked extensions require
    # distinct representatives of one label. The repeated read never gets
    # replenished by an intervening write for that label.
    required = [0, 0]
    stock = [[0, 0], [0, 0]]
    for m, g, a, b in history:
        z = 1 ^ a ^ g
        if m != b:
            stock[z][m] = max(0, stock[z][m]-1)
            stock[z][b] += g
        elif g:
            stock[z][m] = max(1, stock[z][m])
        required[z] = max(required[z], sum(stock[z]))
    require(sorted(required) == [0, (n+1)//2], "missing coverage obstruction")
    require(row["needs"] == [[n+1, (n+3)//2], [n, (n+3)//2]], "control minima")


def verify_path(n, k, record, bit, kind):
    labels, local = record["z"], record["local"].copy()
    require((n, k, bit) == (record["n"], record["k"], record["bit"]), "panel key")
    require(set(labels[:k]) == {0, 1} and set(labels+local) <= {0, 1}
            and len(labels) == len(local) == n, "world")
    history = []
    states = 1+(3*n+k) % 29
    if kind == 0 and n <= 2*k:
        q = [0, 0, -1, -1]
    elif kind == 2:
        q = (n+2*k+bit) % states
    else:
        q = 0 if kind == 0 else (n+k+bit) % (2*k)
    require(q == record["initial"], "paper and physical starts must coincide")
    for i, goal in record["word"]:
        require(0 <= i < n and (not goal or i < k) and goal in (0, 1), "permission")
        m = local[i]
        if kind == 2:
            index = 4*q+2*m+goal
            text = f"align:{states}:{index}".encode()
            code = int(sha256(text).hexdigest()[:16], 16) % (4*states)
            command, write, q = code & 1, code >> 1 & 1, code >> 2
        elif kind == 1 or n > 2*k:
            belief, count = divmod(q, k)
            command = m ^ (goal*belief)
            end = count+goal == k
            write = m ^ int(not end)
            q = (q+goal) % (2*k)
        elif isinstance(q, int):
            command, write = m ^ goal ^ q, m ^ 1
        else:
            num, ones, *seen = q
            command, write = m, 1-m
            z = write ^ goal
            if num == n:
                q = 0 if -1 in seen else seen[1-z] ^ (1-z)
                write = z ^ q
            elif n == 2*k:
                seen[z] = write
                ones = min(k, ones+goal)
                q = ([num+1, ones, *seen] if num+1 < n or -1 not in seen or ones < k
                     else goal)
            else:
                q = [num+1, 0, -1, -1]
        require(command != labels[i] ^ (record["r"]*goal), "correct action in error path")
        local[i] = write
        history.append((m, goal, command, write))
    require(history[0][0] == bit and len(history) == n+min(n, 2*k-1), "wrong length")
    switch, selected, _ = schedule(n, k, history)
    require((switch, selected) == (record["switch"], record["r"])
            and switch <= 2*min(n, 2*k-1), "wrong selected world")
    require(q == record["final_shared"] and local == record["final_local"], "final state")


def main():
    report = ROOT/"results/anonymous-alignment.json.gz"
    data = json.loads(gzip.decompress(report.read_bytes()))
    raw = (ROOT/"experiments/anonymous-alignment.json").read_bytes()
    require(data["study"] == "anonymous-alignment" and data["protocol"] == json.loads(raw)
            and data["sha256"] == sha256(raw).hexdigest(), "alignment protocol")
    rows = data["result"]
    source = ROOT/"experiments/anonymous-partial-edges.json"
    require(sha256(source.read_bytes()).hexdigest() == rows["source"], "original question")
    check_blocks(rows["blocks"])
    require([tree(a) for a in range(2, 11)] == rows["trees"], "policy trees")
    literal = sum(indexed(n) for n in range(2, 6))
    require([r["n"] for r in rows["controls"]] == list(range(3, 66, 2)), "control grid")
    for row in rows["controls"]:
        control(row)
    pairs = [(n, k) for n in range(2, 25) for k in range(2, n+1)]
    pairs += [(50, 11), (98, 49), (99, 50), (127, 64), (512, 150)]
    for (n, k), row in zip(pairs, rows["panels"], strict=True):
        require((n, k) == (row["n"], row["k"]), "population grid")
        for (bit, kind), path in zip(product((0, 1), range(3)), row["paths"], strict=True):
            verify_path(n, k, path, bit, kind)
    print(f"Checked {len(rows['blocks'])} blocks, {literal} complete indexed paths, "
          f"{6*len(pairs)} physical instances and {len(rows['controls'])} failed controls.")


if __name__ == "__main__":
    main()

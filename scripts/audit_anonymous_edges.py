"""Independent replay using suffix endpoints, direct table reads and indexed bodies."""
from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path
import gzip
import json

if __package__:
    from .audit_anonymous_overlap import rebuild
else:
    from audit_anonymous_overlap import rebuild

ROOT = Path(__file__).resolve().parents[1]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def choose(intervals):
    """Break a tie by removing old questions until one side is farther."""
    for left, right in reversed(intervals):
        if left != right:
            return 1 if left < right else -1
    return 1


def extend(intervals, sign, flip, n):
    answer = []
    for left, right in ((0, 0), *intervals):
        l, h = min(-left, sign), max(right, sign)
        if h-l > n:
            break
        answer.append((sign*flip-l, h-sign*flip))
    return tuple(answer)


def radius(intervals, length, n):
    if len(intervals) < length:
        return n
    left, right = intervals[length-1]
    a, b = intervals[0]
    return max(left-a, right-b)


def graph(n):
    @cache
    def step(axis, sign, flip):
        new = extend(axis, sign, flip, n)
        if new[0][0] == 0:
            new = tuple((r, l) for l, r in new)
        # It suffices to check the longest interval. Try all of them here.
        if any(j+n-1-radius(new, j, n) >= (5*n-1)//2 for j in range(1, len(new)+1)):
            return None
        return new

    pending = set()
    ends = 0

    @cache
    def visit(state):
        nonlocal ends
        require(state not in pending, "cycle before stop")
        pending.add(state)
        best = 0
        for a, b in (state, state[::-1]):
            other = choose(b)
            for sign, flip in product((-1, 1), (1, 0)):
                x, y = step(a, sign, flip), step(b, other, flip)
                if x is None or y is None:
                    ends += 1
                else:
                    best = max(best, visit(tuple(sorted((x, y)))))
        pending.remove(state)
        return best+1

    depth = visit(((), ()))
    return dict(n=n, nodes=visit.cache_info().currsize, terminals=ends, depth=depth)


def loop(record):
    n, mode = record["n"], record["mode"]
    states = [((), ())]
    for fixed, sign, other, flip in record["moves"]:
        require(fixed in (0, 1) and abs(sign) == 1 and flip in (0, 1), "learner")
        old = states[-1]
        a, b = old[fixed], old[1-fixed]
        if mode == "recent":
            truncated = b[:n]
        elif mode == "common":
            truncated = b[:len(a)]
        else:
            require(mode == "exit", "unknown policy")
            # On a tie use the exit direction, away from the last edge.
            truncated = tuple((r, l) for l, r in b[:1])+b[-1:]
        require(choose(truncated) == other, "control goal")
        x, y = extend(a, sign, flip, n), extend(b, other, flip, n)
        for j in range(1, max(len(x), len(y))+1):
            cost = radius(x, j, n)+radius(y, j, n)
            require(j-1-cost < (n-1)//2, "alternating finish exists")
        states.append((y, x) if fixed else (x, y))
    start = record["repeat"]
    require(0 <= start < len(states)-1 and states[start] == states[-1], "open loop")


def local_counts():
    result = dict(updates=0, slides=0, inward=0, tied=0)
    for w in range(1, 129):
        middle = [(w-1)//2, w//2]
        for x in range(w+1):
            for end in range(2):
                if w > 1 and x == w*(1-end):
                    continue
                c = middle[end]
                inward = 1 if x <= c else -1
                gap = min(abs(x-c), abs(x-c-1))
                require(gap <= middle[0], "central gap")
                for move, flip in product((inward, -inward), (0, 1)):
                    edge = min(x, x+move)
                    y = x+move*flip
                    first, last = min(edge, 0), max(edge, w-1)
                    new_end = int(edge == last) if edge in (first, last) else end
                    c1 = (first+last+new_end)//2
                    next_gap = min(abs(y-c1), abs(y-c1-1))
                    result["updates"] += 1
                    require(abs(c1-c) <= 1 and abs(c1-edge) <= abs(c-edge), "center move")
                    require(next_gap <= gap+flip and abs(edge-c) <= gap+1, "distance")
                    if last-first+1 > w and w > 1:
                        result["updates"] += 1
                        result["slides"] += 1
                        low = -1 if edge < 0 else 1
                        require(min(y-low, low+w-y) == 1-flip, "slide depth")
                    if move == inward:
                        require(next_gap == max(0, gap-flip) and c == c1, "inward")
                        depth = min(x, w-x)
                        require(min(y, w-y) >= min(middle[0], depth+flip), "depth")
                        if depth >= middle[0]:
                            require(edge in middle, "not central")
                        result["inward"] += 1
                        result["tied"] += 2*x == w
    return result


def physical(rule, example):
    n = example["n"]
    q, r, z = (example[key] for key in ("initial", "r", "z"))
    local = example["local"].copy()
    require(len(local) == len(z) == n and r in (0, 1) and set(z) == {0, 1}, "world")
    require(set(local) <= {0, 1} and 0 <= q < len(rule)//4, "initial state")
    require(len(example["word"]) == (5*n-1)//2, "wrong length")
    previous = None
    for i, g in example["word"]:
        require(0 <= i < n and g in (0, 1), "body or goal")
        require(previous is None or previous == local[i], "did not follow the write")
        action = rule[4*q+2*local[i]+g]
        require(action % 2 != z[i] ^ (r*g), "unexpected success")
        q = action//4
        local[i] = previous = action//2 % 2
    require(example["final"] == [q, local], "final state")


def instance(rule, n, start, bit):
    """Keep all edge positions. Reconsider the raw suffix after each overflow."""
    q, v = start, bit
    pos = [0, 0]
    edges, path = [[], []], []
    lo, hi = [0, 0], [0, 0]
    later = [1, 1]
    first = [0, 0]
    length = (5*n-1)//2
    for t in range(3*(length-n)-1):
        actions = rule[4*q+2*v:4*q+2*v+2]
        signs = [[-1 if (a & 1) == v ^ (r*g) else 1
                  for g, a in enumerate(actions)] for r in (0, 1)]
        free, = [r for r in (0, 1) if signs[r][0] != signs[r][1]]
        distance = [pos[free]-lo[free], hi[free]-pos[free]]
        direction = (later[free] if distance[0] == distance[1]
                     else (1 if distance[1] > distance[0] else -1))
        g = signs[free].index(direction)
        path.append((q, v, g, tuple(pos)))
        q, v1 = actions[g]//4, actions[g]//2 % 2
        for r in (0, 1):
            end = pos[r]+signs[r][g]
            j = min(pos[r], end)
            edges[r].append(j)
            if v != v1:
                pos[r] = end
            lo[r], hi[r] = min(lo[r], j), max(hi[r], j+1)
            if hi[r]-lo[r] > n:
                lo[r], hi[r] = j, j+1
                for k in range(t-1, -1, -1):
                    edge = edges[r][k]
                    if max(hi[r], edge+1)-min(lo[r], edge) > n:
                        first[r] = k+1
                        break
                    lo[r], hi[r] = min(lo[r], edge), max(hi[r], edge+1)
            if j in (lo[r], hi[r]-1):
                later[r] = -1 if j == lo[r] else 1
        v = v1
        for r in (0, 1):
            skip = t+1-length
            if skip < first[r]:
                continue
            left = min(edges[r][skip:])
            q0, v0, _, position = path[skip]
            e0 = position[r]-left
            z = [(e0+v0+j) % 2 for j in range(n)]
            local = [int(j < e0) ^ z[j] for j in range(n)]
            word = [[edges[r][j]-left, path[j][2]] for j in range(skip, t+1)]
            e1 = pos[r]-left
            final = [q, [int(j < e1) ^ z[j] for j in range(n)]]
            result = dict(n=n, start=start, bit=bit, initial=q0, r=r, z=z,
                          skipped=skip, local=local, word=word, final=final)
            physical(rule, result)
            return result
    raise ValueError("no feasible suffix")


def check_period(word, row):
    bits = "".join(map(str, word))
    size = (bits+bits).index(bits, 1)
    cycle = bits[:size]
    rotations = [cycle[i:]+cycle[:i] for i in range(size)]
    phases = [int(s, 2) for s in rotations]
    states = 1 << size
    # Encode pairs by the signs on axis zero. The goal fixes the second sign.
    aligned = int(cycle.count("1")*2 > size)
    switches = [i for i in range(size) if cycle[i] != cycle[i-1]]
    enter, leave = [1]*size, [1]*size
    for i in range(size):
        g = int(cycle[i])
        if i not in switches:
            leave[i-1] = int(g == aligned)
        elif switches.index(i) % 2 == 1:
            enter[i] = int(g == aligned)
            leave[i-1] = 1-enter[i]
    table = []
    for q, g in product(range(states), range(2)):
        edit = 0
        if q in phases:
            i = phases.index(q)
            if int(cycle[i]) == g:
                edit = enter[i]+2*int(enter[i] == leave[i])
        table.append(4*((q*2+g) & (states-1))+edit)
    require(sha256(encode(table)).hexdigest() == row["table"], "period table")
    require(row["word"] == bits and row["period"] == size and row["starts"] == states*size,
            "period domain")
    for i, rotation in enumerate(rotations):
        # A full register of previous inputs determines the same phase.
        require(all(((q << size) | int(rotation, 2)) % states == phases[i]
                    for q in range(states)), "phase mismatch")
    for r in (0, 1):
        x = 0
        visited = []
        for j in range(2*size+1):
            g, q = int(cycle[j % size]), phases[j % size]
            digit = table[2*q+g]
            require(digit//4 == phases[(j+1) % size], "lost phase")
            step = 1 if (digit & 1) ^ (g*r) else -1
            visited.append(min(x, x+step))
            if digit & 2:
                x += step
        for i in range(size):
            drift = abs(visited[i+size]-visited[i])
            require(2*drift >= size and drift == row["drift"][r], "period bound")


def check_group(row, kind, n, states=0, index=0):
    if kind == "overlap":
        slots = rebuild(n, (n+1)//2, "threshold")
        rule = [slots[i//4*2+i % 2] ^ (3*(i//2 % 2)) for i in range(2*len(slots))]
        states = 8*n*(n+1)
    else:
        rule = [int(sha256(f"edge/{states}/{index}/{i}".encode()).hexdigest()[:16], 16)
                % (4*states) for i in range(4*states)]
    runs = 2*states if kind == "overlap" and n <= 12 else 1
    digest, longest = sha256(), None
    for j in range(runs):
        witness = instance(rule, n, j//2, j % 2)
        digest.update(encode(witness))
        if longest is None or witness["skipped"] > longest["skipped"]:
            longest = witness
    require(row == dict(kind=kind, n=n, states=states, variant=index, runs=runs,
                        digest=digest.hexdigest(), longest=longest), "physical panel")


def main():
    report = ROOT/"results/anonymous-edge-game.json.gz"
    study = json.loads(gzip.decompress(report.read_bytes()))
    name = "anonymous-edge-game"
    raw = (ROOT/"experiments"/(name+".json")).read_bytes()
    require(study["study"] == name and study["protocol"] == json.loads(raw)
            and study["sha256"] == sha256(raw).hexdigest(), "protocol")
    rows = study["result"]
    checks = (ROOT/"experiments/anonymous-edge-checks.json").read_bytes()
    require(rows["checks"] == sha256(checks).hexdigest(), "frozen panel")
    require(rows["local"] == local_counts(), "local identities")
    require(rows["games"] == [graph(n) for n in range(2, 7)], "interval graph")
    require([(r["mode"], r["n"]) for r in rows["controls"]]
            == [("exit", 3), ("recent", 3), ("common", 7)], "control panel")
    for row in rows["controls"]:
        loop(row)
    words = [w for h in range(1, 9) for w in product(range(2), repeat=h)]
    for word, row in zip(words, rows["periods"], strict=True):
        check_period(word, row)
    for n, row in zip([*range(2, 33), 41, 63, 64, 97, 128], rows["overlap"], strict=True):
        check_group(row, "overlap", n)
    groups = product((2, 5, 8, 13, 52, 257, 1024), (1, 3, 11, 128), range(3))
    for group, row in zip(groups, rows["general"], strict=True):
        check_group(row, "general", *group)
    runs = sum(r["runs"] for key in ("overlap", "general") for r in rows[key])
    print(f"Checked {runs} indexed paths, {len(words)} periodic words, "
          f"{sum(r['nodes'] for r in rows['games'])} game nodes and 3 policy loops.")


if __name__ == "__main__":
    main()

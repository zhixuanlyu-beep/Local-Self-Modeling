"""Replay the finite parts of the 2k-1 theorem without the research package."""
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import product
import gzip
import json

if __package__:
    from . import audit_anonymous_critical as ref
else:
    import audit_anonymous_critical as ref

ROOT, require = ref.ROOT, ref.require
ABC = "abcdABCD"
MOVES = dict(zip(ABC, product(range(2), repeat=3)))
END = dict(zip(ABC, (1, 0, 0, 1)*2))


def name(s):
    """Compare each end with the first end seen for its goal."""
    first = {}
    result = []
    for i, c in enumerate(s):
        positive = END[c] == first.setdefault(c.isupper(), END[c])
        moves = c.lower() in "bd" or i == 0
        symbol = ("d" if positive else "b") if moves else ("a" if positive else "c")
        result.append(symbol.upper() if c.isupper() else symbol)
    return "".join(result)


def images(s):
    for flip0, flip1, toggle in product(range(2), repeat=3):
        trans = ""
        for i, c in enumerate(s):
            v = ABC.index(c)
            v ^= 2*(flip1 if c.isupper() else flip0)
            if not i and toggle:
                v ^= 3
            trans += ABC[v]
        yield trans


def here(word, bit=0):
    return ref.root([MOVES[c] for c in word], bit)


def cost(axis):
    return sum(max(1, a[2]) for a in axis[2:])


@cache
def basis(w):
    if len(w) == 2 and w.islower() and w[-1] in "ac" and END[w[0]] != END[w[1]]:
        return True
    x, y, m, _ = here(w)
    if not ref.aligned(x[0], y[0]):
        return False
    small, large = sorted((ref.width(x[0]), ref.width(y[0])))
    gap = len(w)+1-small-large
    if gap < 0 or (not gap and (small <= 2 or (small == 3 and large % 2))):
        return False
    for axis in (x, y):
        lower = int(axis[0][0] == 0)
        l, r, q = axis[2+(m ^ lower)]
        full = (l, r)[lower] == max(1, q)
        if ref.width(axis[0])+gap < 2*(cost(axis)+full-1):
            return False
    return True


def opening(source):
    """Expand polarities and both initial writes, including in the opening game."""
    proven, seeds = {}, set()

    def derive(w):
        for size in range(2, min(len(w), 9)+1):
            segment = w[-size:]
            if basis(segment):
                s = name(segment)
                require(basis(s), "asymmetric seed")
                x, y, *_ = here(segment)
                require(max(cost(x), cost(y)) <= 4 and
                        max(ref.width(x[0]), ref.width(y[0])) <= 7, "seed does not fit")
                seeds.add(s)
                return 0
            if segment in proven:
                return proven[segment]
        return None

    rows = 0
    for line in source.splitlines():
        s, goal = line.split()
        require(2 <= len(s) <= 9 and name(s) == s and goal in ("0", "1")
                and s not in proven and not basis(s), "bad instruction")
        batch = {}
        for w in images(s):
            replies = [derive(w+c) for c in ABC if c.isupper() == (goal == "1")]
            require(None not in replies, "missing premise")
            batch[w] = max(replies)+1
        proven.update(batch)
        rows += 1

    raw = [{""}]
    for t in range(17):
        next_layer = set()
        for w in raw[-1]:
            for c in ("ABCD" if t and t % 2 == 0 else "abcd"):
                if derive(w+c) is None:
                    next_layer.add((w+c)[-8:])
        raw.append(next_layer)
    normalized = [set(map(name, layer)) for layer in raw]
    require(raw[15:18] == raw[13:16] and raw[13], "raw layers have not stabilized")
    stable = raw[13] | raw[14]
    for w in stable:
        require(all(a.isupper() != b.isupper() for a, b in zip(w, w[1:])), "goals")
        require(END[w[-1]] == END[w[-3]], "end direction")
        require(sum(c in "aAcC" for c in w[-6:]) <= 1, "hold spacing")
    return dict(rows=rows, depth=max(proven.values()), layers=list(map(len, normalized[:16])),
                stable=sorted(set(map(name, stable))), seeds=sorted(seeds))


def stop(state, t, k):
    for axis in state[:2]:
        lo, hi = axis[1]
        if (max(-lo, hi)+2*k <= t and ref.width(axis[0]) < 2*k and cost(axis) <= k):
            l, h = axis[0]
            require(max(-l, h)+2*k <= t, "premature virtual stop")
            return True
    return False


def shrink(state, t, k):
    x, y, m, _ = state
    if t <= 2*k or ref.width(x[1])+ref.width(y[1]) != t+1:
        return state
    for p in (0, 1):
        if abs(x[1][p]+y[1][p]) == 1:
            def remove(a):
                b = list(a[1])
                b[p] = 0
                require(ref.width(b) >= 1, "empty interval")
                return a[0], tuple(b), *a[2:]
            return remove(x), remove(y), m, False
    return state


def exceptional(k):
    yield "dcd"+"Dd"*(k-1)
    for before in range(k-2):
        yield "dcd"+"Dd"*before+"ADdd"+"Dd"*(k-3-before)+"C"


def tree(k, seeds):
    roots = {}
    for w in seeds:
        roots.setdefault(len(w), set()).add(here(w))
    expected = Counter()
    for w in exceptional(k):
        for tail in images(w[2:]):
            if tail[0] in "bd":
                expected[len(w), here("dc"+tail)] += 1
    front = Counter()
    layers = []
    transfer = cache(ref.step)
    for t in range(2, 4*k):
        front.update(roots.get(t, set()))
        done = cuts = repeats = over = 0
        nxt = Counter()
        for state, count in front.items():
            if stop(state, t, k):
                done += count
                continue
            if any(ref.width(axis[0]) >= 2*k for axis in state[:2]):
                expected[t, (*state[:3], False)] -= count
                over += count
                continue
            temp = shrink(state, t, k)
            cuts += state != temp
            repeats += temp[-1]
            require(all(cost(a) <= k for a in temp[:2]), "representatives")
            g = int(temp[-1] or ref.aligned(temp[0][1], temp[1][1]))
            for d, f in ref.ANSWERS:
                nxt[ref.following(temp, (g, d, f), transfer)] += count
        layers.append([len(front), done, cuts, repeats, over])
        front = nxt
    require(not front and not any(expected.values()), "unmatched exceptional history")
    return dict(k=k, roots=sum(map(len, roots.values())), layers=layers)


def recovery(k):
    """Infer the next goal from depth, branch on every way of breaking growth."""
    early = dropped = 0
    length = 4*k-1
    for base in exceptional(k):
        for w in (images(base) if k == 4 else (base,)):
            current = here(w)
            x = int(ref.width(current[1][0]) == 2*k)
            y = 1-x
            side = int(current[y][0][1] == 0)
            require(ref.width(current[x][0]) == 2*k and not stop(current, len(w), k),
                    "unexpected family")
            while len(w) < length:
                depth = abs(current[x][0][side])
                g = int(depth < 2)
                require(depth <= 2, "unexpected depth")
                keep = []
                for c in ABC[4*g:4*g+4]:
                    after = ref.following(current, MOVES[c])
                    if stop(after, len(w)+1, k):
                        early += 1
                    elif len(w)+1 < length:
                        require(ref.width(after[y][0]) == ref.width(current[y][0])+1
                                and after[y][0][side] == 0, "unexpected surviving reply")
                        keep.append((w+c, after))
                    else:
                        shorter = here(w[2:]+c)
                        require(all(ref.width(p[0]) < 2*k and cost(p) <= k for p in shorter[:2]),
                                "dropping two did not work")
                        if stop(shorter, length-2, k):
                            dropped += 1
                            continue
                        for d, f in ref.ANSWERS:
                            mid = ref.following(shorter, (0, d, f))
                            g2 = int(not stop(mid, length-1, k))
                            for h, b in ref.ANSWERS:
                                end = ref.following(mid, (g2, h, b))
                                require(stop(end, length, k), "two extra answers")
                                dropped += 1
                if len(w)+1 == length:
                    break
                require(len(keep) == 1, "growth is not forced")
                w, current = keep[0]
    return [k, early, dropped]


def control(row):
    k, source, omitted = row["k"], row["source"], row["omitted"]
    require(len(source) == 4*k-1, "control length")
    if omitted == "clip":
        require(basis(source[:6]), "not an aligned seed")
        state = here(source[:6])
        for t, c in enumerate(source[6:], 6):
            g = int(state[-1] or ref.aligned(state[0][1], state[1][1]))
            require(not stop(state, t, k) and MOVES[c][0] == g, "no-clip strategy")
            state = ref.following(state, MOVES[c])
    else:
        require(omitted == "drop" and source == "dcd"+"Dd"*(k-1)+"BB"+"dB"*(k-2),
                "wrong no-drop strategy")
        state = here(source)
    needs = [[ref.width(axis[0]), cost(axis)] for axis in state[:2]]
    require(needs == row["needs"] and all(w >= 2*k for w, _ in needs), "control fits")


def trace(sample):
    rule, row = sample["rule"], sample["record"]
    n, k = row["n"], row["k"]
    z, r, local = row["z"], row["r"], row["local"][:]
    start, paper = row["skipped"], row["paper"]
    require(n == 2*k-1 and len(z) == len(local) == n and set(z[:k]) == {0, 1}
            and set(z+local+[r]) <= {0, 1}, "population")
    require(len(paper) == start+4*k-1 and len(row["word"]) == 4*k-1
            and start >= 0 and len(rule) % 4 == 0 and all(0 <= v < len(rule) for v in rule),
            "paper length or table")
    if k >= 4:
        require(len(paper) <= 2*(4*k-1)+19 and len(row["ranks"]) <= 6
                and row["ranks"] == sorted(set(row["ranks"]), reverse=True), "probe bound")
    if sample["kind"] == "upper":
        require(len(rule) == 8*k, "upper capacity")
        for i, digit in enumerate(rule):
            q, slot = divmod(i, 4)
            m, g = divmod(slot, 2)
            require(digit == 4*((q+g) % (2*k))+2*(m ^ int(q % k+g < k))+(m ^ ((q//k)*g)),
                    "not the symmetric upper table")
    q, b = row["paper_start"], row["paper_bit"]
    require(0 <= 4*q < len(rule) and b in (0, 1), "invalid paper start")
    for i, (g, d, f) in enumerate(paper):
        require((g, d, f) in MOVES.values(), "paper answer")
        if i == start:
            require((q, b) == (row["initial"], row["bit"]), "physical start")
        digit = rule[4*q+2*b+g]
        require((b ^ d)+2*(b ^ f) == digit % 4, "table answer")
        if i >= start:
            idx, goal = row["word"][i-start]
            require(g == goal and 0 <= idx < n and (idx < k or not g)
                    and local[idx] == b and (z[idx] ^ (r*g)) != digit % 2, "not a real failure")
            local[idx] = digit//2 % 2
        q, b = digit//4, digit//2 % 2
    require(local == row["final_local"] and q == row["final_shared"], "wrong final state")
    return 4*k-1


def audit():
    plan = (ROOT/"experiments/anonymous-first-majority.json").read_bytes()
    prereg = (ROOT/"experiments/anonymous-first-majority-checks.json").read_bytes()
    proof = (ROOT/"results/certificates/anonymous-first-majority.txt").read_bytes()
    with gzip.open(ROOT/"results/anonymous-first-majority.json.gz") as archive:
        doc = json.load(archive)
    data = doc["result"]
    require(doc["study"] == "anonymous-first-majority" and doc["protocol"] == json.loads(plan)
            and doc["sha256"] == sha256(plan).hexdigest()
            and data["checks"] == sha256(prereg).hexdigest()
            and json.loads(prereg)["certificate"] == sha256(proof).hexdigest(), "provenance")
    evidence = opening(proof.decode("ascii"))
    require(evidence == data["opening"] and evidence["rows"] == 141, "short inference")
    require(tree(4, evidence["seeds"]) == data["tree"], "answer tree")
    require([recovery(k) for k in range(4, 13)] == data["rescues"], "growth branches")
    require([(v["k"], v["omitted"]) for v in data["controls"]] ==
            list(product(range(4, 21), ("clip", "drop"))), "missing controls")
    for row in data["controls"]:
        control(row)
    panel = (2, 3, 4, 5, 6, 7, 9, 15, 32, 101, 512)
    expected = [(k, kind, bit) for k in panel for kind in
                (("general", "upper") if k < 4 else
                 ("general", "upper", "steady", "grow-0", "hold-0", "grow-1", "hold-1"))
                for bit in ref.BITS]
    require([(x["record"]["k"], x["kind"], x["record"]["paper_bit"])
             for x in data["samples"]] == expected, "missing physical trials")
    mistakes = sum(map(trace, data["samples"]))
    print(f'Checked {evidence["rows"]} rules, {len(evidence["seeds"])} seeds and {mistakes} mistakes')


if __name__ == "__main__":
    audit()

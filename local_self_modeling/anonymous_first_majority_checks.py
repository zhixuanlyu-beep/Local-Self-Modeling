"""Finite cross-checks for the first majority theorem."""
from collections import Counter
from functools import cache
from itertools import product

from . import anonymous_critical as critical
from . import anonymous_first_majority as game
from .anonymous_alignment_checks import arbitrary
from .anonymous_capacity import strikes
from .anonymous_population import minimum, update


def opening():
    book = game.certificate()
    heights = {}
    seeds = set()

    def depth(s):
        if game.seed(s):
            seeds.add(s)
            return 0
        return heights[s]

    for word, (rank, g) in book.items():
        replies = game.LETTERS[4*g:4*g+4]
        heights[word] = 1+max(depth(game.obstruction(word+c, book, rank)) for c in replies)

    layers = [{""}]
    for t in range(game.WARMUP+2):
        g = int(t > 0 and not t % 2)
        nxt = set()
        for word in layers[-1]:
            for c in game.LETTERS[4*g:4*g+4]:
                hit = game.obstruction(word+c, book)
                if hit:
                    depth(hit)
                else:
                    nxt.add(game.normalize((word+c)[1-game.HISTORY:]))
        layers.append(nxt)
    if not layers[-1] or layers[-1] != layers[-3]:
        raise ValueError("opening does not repeat")
    for word in layers[-1] | layers[-2]:
        if (len(word) != game.HISTORY-1 or game.effective(word[-1]) != game.effective(word[-3])
                or sum(not game.decode(c)[2] for c in word[-6:]) > 1):
            raise ValueError("unstable directions or too many holds")
    return dict(rows=len(book), depth=max(heights.values()), layers=list(map(len, layers)),
                stable=sorted(layers[-1] | layers[-2]), seeds=sorted(seeds))


def families(k):
    """The exceptional histories after a width-two alignment, in one orientation."""
    yield "dcd"+"Dd"*(k-1), "BB"+"dB"*(k-2)
    for i in range(k-2):
        yield "dcd"+"Dd"*i+"ADdd"+"Dd"*(k-3-i)+"C", "B"+"dB"*(k-2)


def tree(k, seeds):
    """All continuations to a finish or one of the independently handled exceptions."""
    starts = {}
    for word in seeds:
        starts.setdefault(len(word), set()).add(critical.restore(game.letters(word)))
    special = {critical.restore(game.letters(s)) for s, _ in families(k)}
    # Swapping the two relations, reflecting both axes and changing all bits
    # generate all orientations of the exceptional positions.
    exceptions = set()
    for state in special:
        for mirror, swap, complement in product(range(2), repeat=3):
            axes = state.axes[::1-2*swap]
            pairs = state.worlds[::1-2*swap]
            if mirror:
                axes = tuple(a._replace(left=a.right, right=a.left) for a in axes)
            worlds = []
            for pair in pairs:
                cells = pair[::1-2*(mirror ^ complement)]
                if complement:
                    cells = tuple(type(c)(c.one, c.zero, c.both_one, c.both_zero, c.peak)
                                  for c in cells)
                worlds.append(cells)
            exceptions.add(state._replace(axes=axes, worlds=tuple(worlds), m=state.m ^ complement))

    front, layers = Counter(), []
    step = cache(update)
    for t in range(2, 4*k):
        front.update(starts.get(t, set()))
        nxt = Counter()
        done = cut = repeat = exceptional = 0
        for old, count in front.items():
            if game.finish(old, t, k) is not None:
                done += count
                continue
            if game.overflow(old, k):
                if old._replace(again="") not in exceptions:
                    raise ValueError(f"unknown overflow at {t} {old}")
                exceptional += count
                continue
            state = critical.clip(old, t, 2*k, excess=0)
            cut += old != state
            repeat += bool(state.again)
            for r, pair in enumerate(state.worlds):
                real = sum(c.zero+c.one for c in pair)
                if (minimum(pair)[1] > k or state.u(t, r) > 2*k or
                        not sum(state.axes[r]) <= real <= sum(state.axes[r])+1):
                    raise ValueError("lost a feasible world")
                if state.aligned():
                    z = state.m ^ int(not state.axes[r].left)
                    full = pair[z][3-state.m] == max(1, pair[z].peak)
                    if pair[1-z][3-state.m] or state.u(t, r) < 2*minimum(pair)[1]-2+2*full:
                        raise ValueError("outward-label bound")
            g = int(state.aligned() or bool(state.again))
            for d, f in product(range(2), repeat=2):
                nxt[critical.advance(state, g, d, f, step=step)] += count
        layers.append([len(front), done, cut, repeat, exceptional])
        front = nxt
    if front:
        raise ValueError("tree did not close")
    return dict(k=k, roots=sum(map(len, starts.values())), layers=layers)


def transform(s, flip, swap, reverse_first):
    """Reflect both axes, exchange them, or change only the first write."""
    out = []
    for i, (g, d, f) in enumerate(game.letters(s)):
        toggle = int(not i and reverse_first)
        out.append(game.LETTERS[4*g+2*(d ^ flip ^ (swap*g) ^ toggle)+(f ^ toggle)])
    return "".join(out)


def rescue_words(k):
    for s, w in families(k):
        for i, c in enumerate(w):
            goal = game.decode(c)[0]
            for alt in game.LETTERS[4*goal:4*goal+4]:
                if alt == c:
                    continue
                prefix = s+w[:i]+alt
                if i < len(w)-1 or alt != "A":
                    yield prefix+"d"*(len(w)-1-i), 0
                else:
                    for a, b in product("abcd", repeat=2):
                        yield prefix+a+(b.upper() if a == "d" else b), 2
        yield s+w+"dd", 2


def directed(word, drop):
    """Check a whole scripted paper path including the two extra goals if needed."""
    expected = game.letters(word)
    it = iter(expected)
    path = game.play((len(word)-drop+1)//4, lambda g: next(it, (g, 0, 0)))
    if (path["paper"] != expected or path["skipped"] != drop
            or not path["branch"].startswith("overflow")):
        raise ValueError("wrong overflow path")
    state = critical.restore(expected[drop:])
    return minimum(state.worlds[path["r"]])


def rescues(k):
    variants = list(product(range(2), repeat=3)) if k == 4 else [(0, 0, 0)]
    result = Counter()
    for word, drop in rescue_words(k):
        for variant in variants:
            n, reps = directed(transform(word, *variant), drop)
            if n >= 2*k or reps > k:
                raise ValueError("overflow remained unresolved")
            result[drop] += 1
    return [k, result[0], result[2]]


def controls(k):
    """Two omitted steps leave both fixed worlds too large."""
    s, w = next(families(k))
    for name, source, t0 in (("clip", "DaDadd"+"Dd"*(k-2)+"Bd"*(k-2)+"B", 6),
                             ("drop", s+w, len(s))):
        history = game.letters(source)
        state = critical.restore(history[:t0])
        for t, letter in enumerate(history[t0:], t0):
            if game.finish(state, t, k) is not None:
                raise ValueError("early finish on control")
            if name == "clip" and letter[0] != int(state.aligned() or bool(state.again)):
                raise ValueError("wrong no-clip policy")
            state = critical.advance(state, *letter)
        needs = [minimum(p) for p in state.worlds]
        if len(source) != 4*k-1 or any(a < 2*k and b <= k for a, b in needs):
            raise ValueError("control remained feasible")
        yield dict(k=k, omitted=name, source=source, needs=needs)


def scripted(word):
    rows = []
    for i, (_, d, f) in enumerate(game.letters(word)):
        for m, _ in product(range(2), repeat=2):
            rows.append(4*((i+1) % len(word))+2*(m ^ f)+(m ^ d))
    return rows


def samples(k):
    states = 1+7*k % 29
    rules = [("general", arbitrary(states)), ("upper", strikes(k))]
    if k >= 4:
        rules.append(("steady", [3, 3, 0, 0]))
        first, second = list(families(k))[:2]
        for i, (s, w) in enumerate((first, second)):
            rules.append((f"grow-{i}", scripted(s+w+"dd")))
            rules.append((f"hold-{i}", scripted(s+w[:-1]+"AdD")))
    for name, rule in rules:
        for bit in (0, 1):
            start = (k+bit) % (len(rule)//4) if name in ("general", "upper") else 0
            record = game.challenge(rule, k, start, bit)
            if name == "steady" and record["branch"] != "alternating":
                raise ValueError("lost alternating case")
            yield dict(kind=name, rule=rule, record=record)


def validate():
    data = opening()
    panel = (2, 3, 4, 5, 6, 7, 9, 15, 32, 101, 512)
    return dict(opening=data, tree=tree(4, data["seeds"]),
                rescues=[rescues(k) for k in range(4, 13)],
                controls=[row for k in range(4, 21) for row in controls(k)],
                samples=[row for k in panel for row in samples(k)])

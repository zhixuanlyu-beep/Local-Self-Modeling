"""Extract a fixed-world run of 4k-1 mistakes on 2k-1 bodies, k >= 2."""
from argparse import ArgumentParser
from functools import cache, lru_cache
from hashlib import sha256
from json import dumps
from pathlib import Path

from . import anonymous_critical as critical
from .anonymous_alignment import allowance, materialize
from .anonymous_capacity import replay, strikes
from .anonymous_population import minimum
from .anonymous_simulation import project
from .validation import read_json, read_validation

ROOT = Path(__file__).resolve().parents[1]
CERTIFICATE = ROOT/"results/certificates/anonymous-first-majority.txt"
CHECKS = ROOT/"experiments/anonymous-first-majority-checks.json"
LETTERS = "abcdABCD"
HISTORY = 9
WARMUP = 13


def decode(c):
    v = LETTERS.index(c)
    return v//4, v//2 % 2, v % 2


def letters(word):
    return [decode(c) for c in word]


def effective(c):
    _, d, f = decode(c)
    return d ^ (1-f)


@lru_cache(maxsize=8192)
def normalize(word):
    """Name the first effective direction of each goal + and the first write a flip."""
    names = {}
    out = []
    for i, c in enumerate(word):
        g, d, f = decode(c)
        e = d ^ (1-f)
        flip = f if i else 1
        sign = names.setdefault(g, 1 ^ e)
        out.append(LETTERS[4*g+2*(sign ^ e ^ (1-flip))+flip])
    return "".join(out)


@lru_cache(maxsize=8192)
def seed(word):
    """Input is normalized. The only unaligned entry is the outward hold dc."""
    if word == "dc":
        return True
    t = len(word)
    if not 2 <= t <= HISTORY:
        return False
    state = critical.restore(letters(word))
    if not state.aligned():
        return False
    x, y = sorted(map(sum, state.axes))
    excess = t+1-x-y
    if excess < 0 or (not excess and (x < 3 or (x == 3 and y % 2))):
        return False
    for r, pair in enumerate(state.worlds):
        a = state.m ^ int(not state.axes[r].left)
        full = pair[a][3-state.m] == max(1, pair[a].peak)
        if state.u(t, r) < 2*minimum(pair)[1]-2+2*full:
            return False
    return True


def obstruction(word, book, limit=None):
    """A terminal seed or a strictly earlier instruction on a suffix."""
    if limit is None:
        limit = len(book)
    for size in range(2, min(len(word), HISTORY)+1):
        tail = normalize(word[-size:])
        if seed(tail) or (tail in book and book[tail][0] < limit):
            return tail
    return None


def instructions(source):
    book = {}
    for line in source.splitlines():
        word, digit = line.split()
        if (not 2 <= len(word) <= HISTORY or word != normalize(word)
                or digit not in ("0", "1") or word in book or seed(word)):
            raise ValueError("invalid majority instruction")
        goal = int(digit)
        for c in LETTERS[4*goal:4*goal+4]:
            if not obstruction(word+c, book):
                raise ValueError(f"unjustified instruction {word} {digit} on reply {c}")
        book[word] = len(book), goal
    return book


@cache
def certificate():
    source = CERTIFICATE.read_bytes()
    if sha256(source).hexdigest() != read_json(CHECKS.read_bytes())["certificate"]:
        raise ValueError("changed majority certificate")
    return instructions(source.decode("ascii"))


def finish(state, t, k):
    """Distances can use a shortened interval. Capacity always uses the full trace."""
    for r, axis in enumerate(state.axes):
        if t-max(axis) >= 2*k:
            bodies, reps = minimum(state.worlds[r])
            if bodies < 2*k and reps <= k:
                return r
    return None


def overflow(state, k):
    return any(minimum(pair)[0] >= 2*k for pair in state.worlds)


def growth_goals(t, k):
    """Stay one or two steps inside the long interval if the short one keeps growing."""
    if t not in (2*k+1, 2*k+2):
        raise ValueError("unclassified overflow")
    return [1]*(2*k+3-t)+[0, 1]*(k-2)


def rescue(k, tail, take):
    """tail is the whole provisional window. take(g) also records the paper answer."""
    state = critical.restore(tail)
    for g in growth_goals(len(tail), k):
        letter = take(g)
        tail.append(letter)
        state = critical.advance(state, *letter)
        r = finish(state, len(tail), k)
        if r is not None:
            return 0, r
    # Only here do we drop the first two questions. Both possible relations
    # now fit, but room for the two missing answers still needs to be checked.
    state = critical.restore(tail[2:])
    for g in (0, 1, None):
        r = finish(state, len(tail)-2, k)
        if r is not None:
            return 2, r
        if g is not None:
            letter = take(g)
            tail.append(letter)
            state = critical.advance(state, *letter)
    raise ValueError("no physical majority suffix")


def extend(k, tail, take):
    """Return extra prefix to skip, relation, clipping time and branch."""
    state = critical.restore(tail)
    cut = None
    t = len(tail)
    while t <= 4*k-1:
        r = finish(state, t, k)
        if r is not None:
            return 0, r, cut, "aligned"
        if overflow(state, k):
            if cut is not None:
                raise ValueError("real capacity lost after clipping")
            drop, r = rescue(k, tail, take)
            return drop, r, None, f"overflow-{t-2*k}"
        adjusted = critical.clip(state, t, 2*k, excess=0)
        if adjusted is not state:
            if cut is not None:
                raise ValueError("repeated clip")
            state, cut = adjusted, t
        if t == 4*k-1:
            break
        g = int(state.aligned() or bool(state.again))
        letter = take(g)
        tail.append(letter)
        state = critical.advance(state, *letter)
        t += 1
    raise ValueError("majority deadline")


@cache
def small_proofs():
    from .anonymous_proof_search import CERTIFICATES
    return {p["k"]: p for p in read_validation(CERTIFICATES)
            if p["k"] in (2, 3) and p["n"] == 2*p["k"]-1 and not p["orientation"]}


def small_window(k, take, paper):
    """Use an existing suffix decision graph, allowing either initial read by symmetry."""
    proof = small_proofs()[k]
    index = proof["root"]
    m = proof["nodes"][index-1][0]//2
    while index:
        question, *children = proof["nodes"][index-1]
        if question//2 != m:
            raise ValueError("nonconsecutive small certificate")
        _, d, f = take(question % 2)
        index = children[2*(m ^ d)+(m ^ f)]
        m ^= f
    length = 4*k-1
    if len(paper) < length:
        raise ValueError("short certificate")
    state = critical.restore(paper[-length:])
    return len(paper)-length, finish(state, length, k)


def play(k, ask):
    """ask(g) returns (g,d,f). The paper trajectory may start at any shared state."""
    allowance(2*k-1, k)
    length = 4*k-1
    paper = []
    ranks = []

    def take(g):
        u, d, f = ask(g)
        if u != g or d not in (0, 1) or f not in (0, 1):
            raise ValueError("invalid paper reply")
        paper.append((g, d, f))
        return paper[-1]

    def record(start, r, kind, cut=None):
        switch = len(paper)-start
        if r is None or not 0 < switch <= length:
            raise ValueError("missing physical finish")
        for _ in range(length-switch):
            take(0)
        return dict(paper=paper, skipped=start, switch=switch, r=r, clip=cut,
                    branch=kind, ranks=ranks)

    if k < 4:
        start, r = small_window(k, take, paper)
        return record(start, r, "finite")

    book = certificate()
    suffix = ""
    for i in range(WARMUP+length):
        g, d, f = take(int(i > 0 and not i % 2))
        suffix = (suffix+LETTERS[4*g+2*d+f])[-HISTORY:]
        word = obstruction(suffix, book)
        if word:
            break
    else:
        # Effective directions alternate in one relation from the stable layers on.
        u, v = paper[WARMUP:WARMUP+2]
        r = 1 ^ u[1] ^ u[2] ^ v[1] ^ v[2]
        return record(WARMUP, r, "alternating")

    while word in book:
        rank, g = book[word]
        ranks.append(rank)
        _, d, f = take(g)
        suffix = suffix[-len(word):]+LETTERS[4*g+2*d+f]
        word = obstruction(suffix, book, rank)
        if not word:
            raise ValueError("uncertified suffix")
    start = len(paper)-len(word)
    drop, r, cut, branch = extend(k, paper[start:], take)
    return record(start+drop, r, branch, cut)


def challenge(rule, k, start=0, bit=0):
    """Extract and replay one complete labelled population, even if a prefix is discarded."""
    allowance(2*k-1, k)
    slots = project(rule)
    if (type(start) is not int or not 0 <= start < len(rule)//4 or type(bit) is not int
            or bit not in (0, 1)):
        raise ValueError("invalid paper start")
    states, events = [2*start+bit], []

    def ask(g):
        p = states[-1]
        digit = slots[2*p+g]
        d, f = digit % 2, digit//2 % 2
        events.append((p % 2, g, (p % 2) ^ d, (p % 2) ^ f))
        states.append(digit//4)
        return g, d, f

    path = play(k, ask)
    first = path["skipped"]
    q, initial = divmod(states[first], 2)
    physical = materialize(2*k-1, k, initial, path["switch"], path["r"], events[first:])
    final = replay(rule, path["r"], physical["z"], q, physical["local"], physical["word"])
    if final != [states[-1]//2, physical["final_local"]]:
        raise ValueError("physical replay")
    return dict(**physical, initial=q, final_shared=final[0], paper_start=start, paper_bit=bit,
                **{key: path[key] for key in ("skipped", "ranks", "clip", "paper", "branch")})


def study(plan, **_):
    from .anonymous_first_majority_checks import validate
    return dict(checks=sha256(CHECKS.read_bytes()).hexdigest(), **validate())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("k", type=int)
    parser.add_argument("--rule", type=Path, help="JSON failure table, default is symmetric strikes")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--bit", type=int, default=0)
    args = parser.parse_args()
    try:
        allowance(2*args.k-1, args.k)
        rule = read_json(args.rule.read_bytes()) if args.rule else strikes(args.k)
        print(dumps(challenge(rule, args.k, args.start, args.bit)))
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

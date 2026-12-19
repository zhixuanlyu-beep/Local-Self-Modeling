"""Untrusted shared state: allow any suffix of an abstract error play to be real."""
from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path

from .anonymous_capacity import ranks, replay, strikes
from .anonymous_tree import belief_arena
from .validation import read_json


def obstruction(n, k, ceiling, lookahead):
    """Return a finite question DAG certifying failure of a proposed ceiling.

    Every branch tries a command a and local replacement b. The actual command
    required is 1-a. A fresh environment is admitted at every abstract step.
    """
    root, moves = belief_arena(n, k)
    questions = (1, 0, 3, 2)

    @cache
    def step(mask, question, response):
        m, g = divmod(question, 2)
        a, b = divmod(response, 2)
        result = 0
        for delta, valid in moves[m, g, 1-a, b]:
            subset = mask & valid
            result |= subset << delta if delta >= 0 else subset >> -delta
        return result

    @cache
    def extend(suffixes, question, response):
        out = []
        for mask in (root, *suffixes):
            child = step(mask, question, response)
            if not child:
                break  # longer histories are subsets of shorter histories
            out.append(child)
        return tuple(out)

    @cache
    def force_one(mask, length):
        """Take one already compatible suffix, and make it long enough to refute H."""
        if length == 0:
            return -1
        for question in questions:
            for answer in range(4):
                nxt = step(mask, question, answer)
                if not nxt or force_one(nxt, length-1) is None:
                    break
            else:
                return question
        return None

    @cache
    def shortcut(suffixes):
        for length in range(len(suffixes), 0, -1):
            if force_one(suffixes[length-1], ceiling+1-length) is not None:
                return length
        return 0

    @cache
    def force(suffixes, budget):
        if shortcut(suffixes):
            return -1
        if budget:
            for question in questions:
                if all(force(extend(suffixes, question, answer), budget-1) is not None
                       for answer in range(4)):
                    return question
        return None

    if force((), lookahead) is None:
        raise ValueError(f"inconclusive finite lookahead at {(n, k, ceiling, lookahead)}")

    # Write children first. Merge identical subtrees, even for different beliefs.
    nodes, index = [], {}

    def add(q, child_ids):
        row = (q, *child_ids)
        if row not in index:
            nodes.append(list(row))
            index[row] = len(nodes)
        return index[row]

    @cache
    def tree(mask, left):
        if not left:
            return 0
        q = force_one(mask, left)
        return add(q, [tree(step(mask, q, a), left-1) for a in range(4)])

    @cache
    def extract(suffixes, budget):
        q = force(suffixes, budget)
        if q == -1:
            i = shortcut(suffixes)
            return tree(suffixes[i-1], ceiling+1-i)
        return add(q, [extract(extend(suffixes, q, a), budget-1) for a in range(4)])

    start = extract((), lookahead)
    for fn in (step, extend, force_one, shortcut, force, tree, extract):
        fn.cache_clear()
    return dict(n=n, k=k, ceiling=ceiling, lookahead=lookahead, root=start, nodes=nodes)


def worst_word(rule, n, k):
    """All starts and labels. Lift a longest count path to actual physical bodies."""
    worst, cases = -1, []
    for a, c, r in product(range(1, k), range(n-k+1), range(2)):
        counts = (a, k-a, c, n-k-c)
        values = ranks(rule, counts, r)
        if None in values.values():
            raise ValueError("cycle in proposed upper construction")
        highest = max(values.values())
        cases.append([a, c, r, highest])
        if highest <= worst:
            continue
        worst = highest
        state = next(s for s, depth in values.items() if depth == worst)
        q, *x = state
        z = [i % 2 for i, size in enumerate(counts) for _ in range(size)]
        initial = [bit for j, size in enumerate(counts) for bit in [1]*x[j]+[0]*(size-x[j])]
        word, local = [], initial[:]
        for remaining in range(worst, 0, -1):
            for b, g in product(range(n), range(2)):
                if b >= k and g:
                    continue
                entry = rule[4*q+2*local[b]+g]
                if entry % 2 == z[b] ^ (g*r):
                    continue
                new = x[:]
                new[z[b]+2*int(b >= k)] += entry//2 % 2-local[b]
                if values[entry//4, *new] == remaining-1:
                    word.append([b, g])
                    local[b] = entry//2 % 2
                    q, x = entry//4, new
                    break
            else:
                raise ValueError("missing maximal edge")
        if replay(rule, r, z, state[0], initial, word) != [q, local]:
            raise ValueError("lifted path")
        witness = dict(initial=state[0], local=initial, z=z, r=r, word=word, final=[q, local])
    return dict(n=n, k=k, maximum=worst, cases=cases, witness=witness)


def study(plan, **_):
    choices = Path(__file__).resolve().parents[1]/"experiments/anonymous-suffix-tables.json"
    tables = read_json(choices.read_bytes())
    lower = [obstruction(*spec) for spec in tables["lower"]]
    upper = []
    for spec in tables["upper"]:
        n, k = spec["n"], spec["k"]
        if "rule_name" in spec:
            rule = tables[spec["rule_name"]]
        else:
            rule = spec["rule"] if "rule" in spec else strikes(k)
        panel = worst_word(rule, n, k)
        if panel["maximum"] != spec["cost"]:
            raise ValueError("cost mismatch")
        upper.append(dict(rule=rule, **panel))
    return dict(lower=lower, upper=upper, tables_sha256=sha256(choices.read_bytes()).hexdigest())

"""Two known deterministic machines: a common experiment followed by recovery."""
from collections import Counter, deque
from functools import lru_cache
from itertools import combinations, product

from .composition_delivery_feedback import game
from .composition_no_reset import cases, solve

BITS = (0, 1)


def step(law, q, a):
    j = 2*q + a
    return law[0][j], law[1][j]


@lru_cache(maxsize=65536)
def recover(law, menu, q, tail):
    """Shortest additional word after identification, with the suffix still live."""
    queue = deque([(q, tail, ())])
    seen = {(q, tail)}
    width = len(menu[0])
    while queue:
        state, suffix, path = queue.popleft()
        for a in BITS:
            t, bit = step(law, state, a)
            word = suffix + (a,)
            if bit and word in menu:
                return path + (a,)
            key = t, word[1:] if len(word) == width else word
            if key not in seen:
                seen.add(key)
                queue.append((*key, path + (a,)))
    return None


def certificate(laws, menu, errors, reports=1):
    """Return optimal depth, common word, two completions or a closed losing set."""
    laws = tuple((tuple(t), tuple(e), s) for t, e, s in laws)
    menu = tuple(map(tuple, menu))
    if (len(laws) != 2 or not menu or not menu[0] or len(set(map(len, menu))) != 1
            or errors < 0 or reports < 1):
        raise ValueError("two laws, equal nonempty words, positive reports and nonnegative errors required")
    start = (laws[0][2], laws[1][2], (), 0)
    queue = deque([(start, ())])
    seen = {start}
    best = None
    while queue:
        (p, q, suffix, distance), path = queue.popleft()
        if best and len(path) >= best[0]:
            continue
        for a in BITS:
            x, b = step(laws[0], p, a)
            y, c = step(laws[1], q, a)
            word = suffix + (a,)
            tail = word[1:] if len(word) == len(menu[0]) else word
            d = distance + reports * (b != c)
            hits = (b and word in menu, c and word in menu)
            if not all(hits) and d <= 2*errors:
                key = (x, y, tail, d)
                if key not in seen:
                    seen.add(key)
                    queue.append((key, path + (a,)))
                continue
            ends = tuple(() if hit else recover(law, menu, state, tail)
                         for hit, law, state in zip(hits, laws, (x, y)))
            if None not in ends:
                candidate = len(path)+1+max(map(len, ends)), path+(a,), ends
                if best is None or candidate < best:
                    best = candidate
    if best:
        return dict(depth=best[0], prefix=best[1], completions=best[2])
    return dict(depth=None, closed=sorted(seen))


def machines(n):
    for t in product(range(n), repeat=2*n):
        for e in product(BITS, repeat=2*n):
            yield t, e, 0


def small_cases():
    """Unordered law pairs up to exchange, all labels with start zero."""
    groups = {n: list(machines(n)) for n in (1, 2)}
    for i, j in ((1, 1), (1, 2), (2, 2)):
        for length in range(1, 4):
            words = list(product(BITS, repeat=length))
            good = {}
            for law in groups[i] + groups[j]:
                good[law] = set()
                for word in words:
                    q = 0
                    for a in word:
                        q, b = step(law, q, a)
                    if b:
                        good[law].add(word)
            pairs = combinations(groups[i], 2) if i == j else product(groups[i], groups[j])
            for first, second in pairs:
                l, r = good[first], good[second]
                for menu in product(sorted(l-r), sorted(r-l)):
                    yield (first, second), menu


def check(laws, menu, errors, reports=1):
    cert = certificate(laws, menu, errors, reports)
    expected = game(laws, menu, errors, reports)[0]
    if cert["depth"] != expected:
        raise ValueError(f"distance and feedback game disagree: {laws} {menu} {cert} {expected}")
    return cert


def one_shot(laws, menu):
    """A checkable sufficient obstruction specific to the calibrated ordered pair."""
    low, high = laws
    trigger = menu[1][0]
    wait = 1-trigger
    if (step(low, low[2], wait)[0] != low[2] or step(high, high[2], wait)[0] != high[2]
            or step(low, low[2], wait)[1] != step(high, high[2], wait)[1]):
        return False
    # After the first trigger no new menu execution can ever succeed in high.
    trap = set(range(len(high[0])//2)) - {high[2]}
    if step(high, high[2], trigger)[0] not in trap:
        return False
    for state in trap:
        if any(step(high, state, a)[0] not in trap for a in BITS):
            return False
        for word in menu:
            q = state
            for a in word:
                q, b = step(high, q, a)
            if b:
                return False
    # Check that high's unique opportunity separates only at its last bit.
    for i, word in enumerate(menu):
        x, y = low[2], high[2]
        for j, a in enumerate(word):
            x, b = step(low, x, a)
            y, c = step(high, y, a)
            if j < len(word)-1 and b != c:
                return False
        if (b, c) != (1-i, i):
            return False
    return True


def deadline_example():
    """Post-search construction. Three diagnostic steps overlap a mandatory word."""
    transitions = tuple(min(q+1, 4) for q in range(5) for _ in BITS)
    laws = tuple((transitions, (bit,)*6 + (1-bit, bit, 0, 0), 0) for bit in BITS)
    menu = ((0, 0, 0, 0), (0, 0, 0, 1))
    separate = solve(laws, menu, "control")[0]
    online = check(laws, menu, 1)
    return dict(laws=laws, menu=menu, separate=separate, online=online)


def study(plan, **_):
    rows, examples, comparison = [], {}, Counter()
    mechanisms = Counter()
    for idx, (laws, menu) in enumerate(cases()):
        separate = solve(laws, menu, "control")[0]
        clean = check(laws, menu, 0)
        one, two, three = [check(laws, menu, 1, r) for r in (1, 2, 3)]
        key = outcome(separate, one["depth"])
        comparison[key] += 1
        if one_shot(laws, menu):
            kind = "one_shot"
        elif solve(laws, menu, "control", visible=False)[0] is not None:
            kind = "common_word"
        else:
            kind = "diagnostic_prefix"
        mechanisms[kind+"/"+key] += 1
        if key not in examples:
            examples[key] = dict(index=idx, laws=laws, menu=menu, clean=clean, noisy=one)
        rows.append([separate, clean["depth"], one["depth"], two["depth"], three["depth"]])
    counts, witnesses = Counter(), {}
    for laws, menu in small_cases():
        separate, strategy = solve(laws, menu, "control")
        noisy = check(laws, menu, 1)
        key = outcome(separate, noisy["depth"])
        counts[key] += 1
        if key not in witnesses:
            witnesses[key] = dict(laws=laws, menu=menu, separate=strategy, online=noisy)
    return dict(baseline_comparison=comparison, small_comparison=counts, small_first=witnesses,
                columns=["separate_probes", "online_clean", "single", "double", "triple"],
                baseline_rows=rows, examples=examples, mechanisms=mechanisms,
                post_search_deadline=deadline_example())


def outcome(separate, online):
    return ("separate_loss" if separate is None else "separate_win") + (
        "/online_loss" if online is None else "/online_win")

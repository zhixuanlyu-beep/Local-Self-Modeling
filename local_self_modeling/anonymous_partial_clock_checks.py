"""Finite checks of the mixed-clock period, two-state count boundary and window proof."""
from collections import Counter
from functools import lru_cache
from itertools import product

from .anonymous_clock import BITS, fast_word, short_word, slots
from .anonymous_clock_checks import ALPHABET, require
from .anonymous_exact import evaluate, expand
from .anonymous_partial_clock import analyze, attaining, challenge, cost, fewest_fresh, optimum


def period_counts(n, k):
    """Compose all short periods. Encode the relation on both count axes as a bit matrix."""
    stride = n-k+1
    axis = stride*(k+1)
    width = axis*2
    units = sum(1 << (i*width) for i in range(width))
    identity = sum(1 << (i*(width+1)) for i in range(width))
    instructions = []
    for row in ALPHABET:
        effects = Counter()
        for j in range(width):
            r, index = divmod(j, axis)
            e, y = divmod(index, stride)
            for g, edit in enumerate(row):
                sign = 2*((edit & 1) ^ r*g)-1
                delta = sign*(edit//2)
                if 0 <= e+sign <= k:
                    effects[delta*stride] |= 1 << j
                if not g and 0 <= y+sign < stride:
                    effects[delta] |= 1 << j
        instructions.append([(units*mask, jump) for jump, mask in effects.items()])

    def finite(matrix):
        if matrix & identity:
            return False
        top = (1 << width)-1
        live = top
        while live:
            edges = matrix & (units*live)
            before = 0
            while edges:
                j = (edges.bit_length()-1)//width
                before |= 1 << j
                edges &= (1 << (j*width))-1
            if live == before:
                return False
            live = before
        return True

    counts, results = {identity: 1}, []
    for period in range(1, 2*k+1):
        nxt = Counter()
        for code in instructions:
            for matrix, number in counts.items():
                dest = 0
                for mask, delta in code:
                    source = matrix & mask
                    dest |= source << delta if delta >= 0 else source >> -delta
                nxt[dest] += number
        counts = nxt
        require(sum(counts.values()) == 16**period, "missing periods")
        results.append(sum(size for matrix, size in counts.items() if finite(matrix)))
    require(results == [0]*(2*k-1)+[4*k], "unexpected clock census")
    return dict(n=n, k=k, counts=results)


@lru_cache(maxsize=None)
def append(values, row, r):
    """Three minimum deletion costs, shifted so the minimum is zero."""
    after = [v+1 for v in values]
    for g, c in enumerate(row):
        s = 2*((c & 1) ^ (r*g))-1
        for x in range(3):
            if 0 <= x+s <= 2:
                y = x+s*(c//2)
                after[y] = min(after[y], values[x])
    offset = min(after)
    require(offset in BITS and after[1] <= offset+1, "count profile out of range")
    return tuple(min(cost, after[1]+1)-offset for cost in after), offset


def boundary():
    """Check both overlapping windows simultaneously, for all positive extra counts."""
    blank = (0, 0, 0)
    layer = {(1, tuple((append(blank, row, r)[0], blank, 0, 0) for r in BITS))
             for row in ALPHABET}
    sizes = [len(layer)]
    while True:
        children = set()
        for slack, states in layer:
            for row in ALPHABET:
                following, adjusted = [], []
                after, loss = slack+1, 0
                for r, (full, suffix, difference, clipped_cost) in enumerate(states):
                    a, i = append(full, row, r)
                    b, j = append(suffix, row, r)
                    new_difference = difference+i-j
                    require(new_difference in BITS, "first-row deletion")
                    following.append((a, b, new_difference, min(2, clipped_cost+i)))
                    after -= i
                    saved = int(difference > j)
                    adjusted.append(clipped_cost-saved)
                    loss += saved
                require(after >= slack, "slack decreased")
                if slack+loss <= 3:
                    require(min(adjusted) == 0, "two costly overlapping windows")
                if after <= 3:
                    children.add((after, tuple(following)))
        sizes.append(len(children))
        if children == layer:
            return sizes
        require(len(sizes) <= 20, "no boundary closure")
        layer = children


# A positive row, a negative row, a neutral test, or a test scoring at an endpoint.
LETTERS = ((1, 0), (-1, 0), (0, 0), (0, 1))


def packing(k, word):
    """Maximum total excess over pairwise disjoint intervals."""
    best = [0]
    for stop in range(len(word)):
        score = LETTERS[word[stop]][1]-(k-1)
        value = best[-1]
        for start in range(stop, -1, -1):
            w, guard = LETTERS[word[start]]
            score += w
            value = max(value, score+guard+best[start])
        best.append(value)
    return best[-1]


def coverage(k, length):
    """Compare interval packing with literal removal of positive rows."""
    @lru_cache(maxsize=None)
    def remove(word):
        best = 0
        for c in word:
            w, guard = LETTERS[c]
            best = max(guard, best+w)
            if best+guard >= k:
                return 1+min(remove(word[:i]+word[i+1:]) for i, j in enumerate(word) if j == 0)
        return 0

    histogram = Counter()
    for size in range(1, length+1):
        for word in product(range(4), repeat=size):
            score = packing(k, word)
            require(score == remove(word), "deletion duality")
            histogram[score] += 1
    remove.cache_clear()
    return dict(k=k, length=length, counts=[histogram[i] for i in range(max(histogram)+1)])


def seams(k, extras):
    """Try every extremal orientation and every alternate flip on the first seam."""
    steps = k+extras-1
    cases = 0
    for first, last, flip in product((-1, 1), repeat=3):
        e, target = (k-1 if first == 1 else 1), (1 if last == 1 else k-1)
        positions = {e, e+flip}
        for _ in range(steps):
            positions = {x+d for x in positions for d in (-1, 1) if 0 <= x+d <= k}
        require(target in positions, "seam parity")
        cases += 1
    return cases


def example(n, k, h, indexed):
    table = slots(fast_word(h))
    value = cost(n, k, h)
    data = dict(n=n, k=k, block=h, maximum=value)
    words = []
    for r in BITS:
        require(analyze(n, k, table, r, False) == value, "mixed clock cost")
        path = attaining(n, k, h, r)
        require(len(path["word"]) == value, "constructive worst path")
        if indexed:
            words.append(path)
    if indexed:
        require(evaluate(expand(dict(slots=table)), n, k)["maximum"] == value,
                "grouped physical calculation")
        data["words"] = words
    if h == n:
        require(value == optimum(n, k), "best block length")
        start = n-k+1
        sample = challenge(n, k, table, start)
        require(sample["skipped"] == k-1, "lookahead not sharp")
        if indexed:
            data["challenge"] = sample
        # Every earlier start contains the complete forbidden block for both relations.
        rows = fast_word(n)*3
        for skip in range(k-1):
            first = start+skip
            for r in BITS:
                needed, _, _ = fewest_fresh(k, r, rows[first:first+value])
                require(needed > n-k, "unexpected earlier deletion path")
    return data


def broken(k):
    count = 0
    sample = None
    for p, up, other in product(BITS, repeat=3):
        table = slots(short_word(k, p, up, other))
        result = analyze(k+1, k, table, p)
        require(result["maximum"] is None, "an old short period survived")
        count += 1
        if not p and up and other:
            sample = result["witness"]
    return dict(k=k, tested=count, cycle=sample)


def checks(config):
    horizon = config["all_cases_through_n"]
    layers = boundary()
    require(layers == config["two_representative_pruning"], "different boundary layers")
    experiments = [(n, k, h) for n in range(2, horizon+1) for k in range(2, n+1)
                   for h in range(k, n+2)]
    experiments.extend(map(tuple, config["large_cases"]))
    return dict(boundary=layers, periods=[period_counts(*case) for case in config["period_census"]],
                packing=[coverage(k, config["interval_packing_through_length"])
                         for k in config["representative_counts"]],
                seam_cases=sum(seams(k, n-k) for n in range(3, horizon+1) for k in range(3, n+1)),
                broken=[broken(k) for k in range(2, horizon+1)],
                examples=[example(n, k, h, n <= config["indexed_through_n"])
                          for n, k, h in experiments])

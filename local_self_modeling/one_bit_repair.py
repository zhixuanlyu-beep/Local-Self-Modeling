"""Exact certificates for a flag-controlled learner under arbitrary question delays."""
from collections import deque
from hashlib import sha256
from pathlib import Path

from .mistake_memory import edges, longest
from .one_bit_scan import DECODER, panel
from .strike_threshold import extension

WINNER = (1, 14266998)


def digits(flags, auxiliary):
    """Return 16 octal edits in flag, goal, code, action order."""
    out = []
    if not 0 <= flags < 256 or not 0 <= auxiliary < 8**8:
        raise ValueError("invalid one-bit rule")
    for f in (0, 1):
        for g in (0, 1):
            for m in (0, 1):
                for a in (0, 1):
                    i = 4*f + 2*m + a
                    ref = (1 if m == a else 2) + 4*((flags >> i) & 1)
                    out.append((auxiliary >> (3*i)) & 7 if g else ref)
    if not all(out):
        raise ValueError("a zero digit is an immediate error self-loop")
    return out


def error_step(s, n, b, g, desired, rule):
    flag = s >> (n+4)
    m = (s >> b) & 1
    address = n+2*m+g
    a = (s >> address) & 1
    if a == desired:
        return s
    d = rule[8*flag+4*g+2*m+a]
    return s ^ ((d & 1) << b) ^ ((d >> 1 & 1) << address) ^ ((d >> 2) << (n+4))


def graph(z, relation, rule):
    n = len(z)
    out = []
    for s in range(1 << (n+5)):
        row = []
        for i in range(n+2):
            b, g = i % n, i//n
            t = error_step(s, n, b, g, z[b] ^ (relation*g), rule)
            if t != s:
                row.append((i, t))
        out.append(row)
    return out


def extra(s, m, rule):
    """Project a reference-only failure to the two-representative state."""
    flag = s >> 6
    a = (s >> (2+2*m)) & 1
    edit = rule[8*flag+2*m+a]
    t = s ^ ((edit >> 1 & 1) << (2+2*m)) ^ ((edit >> 2) << 6)
    return t, edit & 1


def upper(rule, r, factor):
    """Core heights with one unit charged for every step, and credit per corrected extra E."""
    base = graph((0, 1), r, rule)
    weighted = [[(t, 1) for _, t in row] for row in base]
    for s, row in enumerate(weighted):
        for m in (0, 1):
            t, corrected = extra(s, m, rule)
            row.append((t, 1-factor*corrected))
    value = [0]*128
    for _ in range(128):
        update = [max([0]+[value[t]+cost for t, cost in row]) for row in weighted]
        if update == value:
            return value
        value = update
    raise ValueError("no potential at this slope")


def order(graph):
    indegree = [0]*len(graph)
    for row in graph:
        for _, nxt in row:
            indegree[nxt] += 1
    queue = deque(s for s, v in enumerate(indegree) if not v)
    result = []
    while queue:
        s = queue.popleft()
        result.append(s)
        for _, t in graph[s]:
            indegree[t] -= 1
            if not indegree[t]:
                queue.append(t)
    if len(result) != len(graph):
        raise ValueError("stationary cycle in listed survivor")
    return result


def lower(rule, relation):
    """A long path through a pivot. One fresh body enables a return to the pivot."""
    core = graph((0, 1), relation, rule)
    sequence = order(core)
    incoming = [(s, ()) for s in range(128)]
    outgoing = [()]*128
    for s in sequence:
        start, path = incoming[s]
        for label, t in core[s]:
            if len(incoming[t][1]) <= len(path):
                incoming[t] = start, path+(label,)
    for s in reversed(sequence):
        outgoing[s] = max(((label,)+outgoing[t] for label, t in core[s]), key=len, default=())
    best = (-1, -1)
    example = None
    for pivot in sequence:
        for m in (0, 1):
            t, corrected = extra(pivot, m, rule)
            if not corrected or t == pivot:
                continue
            routes = {t: ()}
            for u in sequence:
                if u in routes:
                    for label, v in core[u]:
                        if v not in routes or len(routes[v]) <= len(routes[u]):
                            routes[v] = routes[u]+(label,)
            if pivot in routes:
                start, prefix = incoming[pivot]
                suffix = outgoing[pivot]
                key = (len(routes[pivot])+1, len(prefix)+len(suffix))
                if key > best:
                    best = key
                    example = dict(relation=relation, initial=start, prefix=prefix,
                                   pivot=pivot, old_code=m, loop=routes[pivot], suffix=suffix)
    return max(map(len, outgoing)), best, example


def classify_survivors(scan):
    rows = []
    for f, _, identifiers in scan:
        for auxiliary in identifiers:
            for d in DECODER:
                rule = digits(f+d, auxiliary)
                pairs = [lower(rule, r) for r in (0, 1)]
                _, key, witness = max(pairs, key=lambda pair: pair[1])
                if key[0] != 10 or key[1] < 18:
                    raise ValueError("insufficient lower certificate")
                rows.append(dict(flags=f+d, auxiliary=auxiliary, heights=[p[0] for p in pairs],
                                 repeat=key[0], base=key[1], witness=witness))
    return rows


def finite_checks(rule):
    results = []
    for n in range(2, 9):
        runs = []
        for k in range(n-1):
            z = (0, 1)+(0,)*k+(1,)*(n-2-k)
            runs.append([longest(graph(z, r, rule))["maximum"] for r in (0, 1)])
        results.append(runs)
    return results


def representatives():
    rows = []
    for k in range(2, 9):
        for zeros in range(1, k):
            z = (0,)*zeros+(1,)*(k-zeros)
            for r in (0, 1):
                for threshold in (k-1, k):
                    g = edges(z, r, threshold, True, k)
                    case = longest(g)
                    if threshold == k and (case["maximum"] is None or case["maximum"] > 7*k+2):
                        raise ValueError("strike bound contradicted")
                    rows.append(dict(k=k, zeros=zeros, relation=r, threshold=threshold, **case))
    return rows


def study(plan, **_):
    folder = Path(__file__).resolve().parents[1] / "experiments"
    extra_plans = {name: sha256((folder/name).read_bytes()).hexdigest()
                   for name in ("unrestricted-bit.json", "one-bit-rank.json", "strike-threshold.json")}
    scan = panel()
    chosen = digits(*WINNER)
    return dict(protocols=extra_plans, scan=scan, rules=classify_survivors(scan),
                winner=chosen, potential=[upper(chosen, r, 10) for r in (0, 1)],
                finite=finite_checks(chosen), representatives=representatives(), threshold=extension())

"""Exact worst-case mistake ranks with no coverage requirement."""
from itertools import product

from .stationary_tables import ALL, ANONYMOUS, DIGITS, PROPOSED, rule_number


def oriented(relation):
    return rule_number(lambda m, g, a: 1 if m != ((1-a) ^ (relation*g)) else 2)


def fixtures(n):
    return [z for z in product(range(2), repeat=n) if z[0] != z[1]]


def questions(n):
    return [(b, 0) for b in range(n)]+[(0, 1), (1, 1)]


def errors(z, relation):
    n = len(z)
    graph = []
    for s in range(1 << (n+4)):
        targets = []
        for i, (b, g) in enumerate(questions(n)):
            m = (s >> b) & 1
            position = n+2*m+g
            a = (s >> position) & 1
            if a != z[b] ^ (g*relation):
                targets.append((i, 4*g+2*m+a, (s, s ^ (1 << b), s ^ (1 << position),
                                                s ^ (1 << b) ^ (1 << position))))
        graph.append(targets)
    return graph


def simultaneous(graph):
    """Layer k contains rules guaranteeing at most k errors from a given state."""
    ready = [0 if row else ALL for row in graph]
    starts = [[], []]
    while True:
        universal = ALL
        for bits in ready:
            universal &= bits
        starts[0].append(ready[0])
        starts[1].append(universal)
        nxt = []
        for s, row in enumerate(graph):
            new = ALL
            for _, digit, states in row:
                possible = 0
                for mask, child in zip(DIGITS[digit], states):
                    possible |= mask & ready[child]
                new &= possible
            nxt.append(new)
        if ready == nxt:
            return starts
        ready = nxt


def intersect(curves):
    result = [[], []]
    for j in (0, 1):
        for k in range(max(len(c[j]) for c in curves)):
            bits = ALL
            for c in curves:
                bits &= c[j][min(k, len(c[j])-1)]
            result[j].append(bits)
        while len(result[j]) > 1 and result[j][-1] == result[j][-2]:
            result[j].pop()
    return result


def rank(bits, rule):
    return next((k for k, winners in enumerate(bits) if winners & (1 << rule)), None)


def profile(bits):
    finite = bits[-1]
    first = next((i for i, mask in enumerate(bits) if mask), None)
    excellent = bits[first] if first is not None else 0
    example = (excellent & -excellent).bit_length()-1 if excellent else None
    sizes = [v.bit_count() for v in bits]
    return dict(finite=finite.bit_count(), anonymous=(finite & ANONYMOUS).bit_count(),
                minimum=first, minimizers=excellent.bit_count(), example=example,
                cumulative=sizes, masks=[v.to_bytes(8192, "little").hex() for v in bits],
                oriented=[rank(bits, oriented(r)) for r in range(2)],
                old=rank(bits, PROPOSED))


def profiles(n):
    relations = [intersect([simultaneous(errors(z, r)) for z in fixtures(n)]) for r in (0, 1)]
    return [[profile(bits) for bits in row] for row in relations + [intersect(relations)]]


def cycle(graph, rule):
    """Extract an error-only lasso from zero, retaining every digit read."""
    path, offsets, done = [], {}, set()

    def visit(s):
        if s in offsets:
            return path.copy(), offsets[s]
        if s in done:
            return None
        offsets[s] = len(path)
        for label, digit, targets in graph[s]:
            path.append((label, digit))
            found = visit(targets[(rule >> (2*digit)) & 3])
            if found:
                return found
            path.pop()
        del offsets[s]
        done.add(s)
        return None

    return visit(0)


def obstructions(records):
    """Reuse each explicit path over all tables agreeing on its queried digits."""
    live = ALL
    cases = []
    for record in records[:2]:
        n = record["bodies"]
        good = record["profiles"][2][0]["masks"][-1]
        survivors = int.from_bytes(bytes.fromhex(good), "little")
        remaining = live & ~survivors
        graphs = [(z, r, errors(z, r)) for z in fixtures(n) for r in (0, 1)]
        certificates = []
        while remaining:
            rule = (remaining & -remaining).bit_length()-1
            options = []
            for z, r, graph in graphs:
                example = cycle(graph, rule)
                if example is not None:
                    path, at = example
                    group = ALL
                    for _, digit in path:
                        group &= DIGITS[digit][(rule >> (2*digit)) & 3]
                    if group & survivors:
                        raise ValueError("cycle contradicts finite rank")
                    labels = [label for label, _ in path]
                    count = (group & remaining).bit_count()
                    item = [rule, z, r, labels[:at], labels[at:], count]
                    options.append((count, -len(path), group, item))
            if not options:
                raise ValueError("no certificate for a losing rule")
            _, _, group, item = max(options)
            certificates.append(item)
            remaining &= ~group
        cases.append(dict(bodies=n, excluded=(live & ~survivors).bit_count(),
                          certificates=certificates))
        live = survivors
    if live:
        raise ValueError("the three-body obstruction is incomplete")
    return cases


def delay_witness(size):
    from .stationary_tables import PARITY, TRAIN, score, step

    state = mistakes = 0
    for i in (4, 5)*size:
        new = step(state, PARITY, TRAIN[i])
        mistakes += int(new != state)
        state = new
    delayed = score(state, PARITY)
    for i in tuple(range(6))*2:
        state = step(state, PARITY, TRAIN[i])
    return dict(repetitions=size, mistakes=mistakes, delayed=delayed, recovered=score(state, PARITY))


def study(plan, **_):
    from hashlib import sha256
    from pathlib import Path
    from .mistake_memory import control_panels, projection

    folder = Path(__file__).resolve().parents[1] / "experiments"
    protocols = {p: sha256((folder/p).read_bytes()).hexdigest()
                 for p in ("mistake-extensions.json", "mistake-projection.json")}
    rows = [dict(bodies=n, profiles=profiles(n)) for n in plan["body_counts"]]
    return dict(protocols=protocols, rules=[oriented(r) for r in plan["relations"]],
                records=rows, obstructions=obstructions(rows), delayed=delay_witness(1000),
                memory=control_panels(plan["body_counts"]), projection=projection())

"""A universal all-error adversary against index-blind learners with one local bit.

Encode a failure entry as action + 2*new_bit + 4*new_shared_state.
There is no need to constrain success edits in the lower bound.
"""
from collections import deque
from hashlib import sha256
from itertools import product
from pathlib import Path

from .evidence import check_replay


def machine(size, update):
    table = []
    for state, m, g in product(range(size), range(2), range(2)):
        a, new_m, after = update(state, m, g)
        if a not in (0, 1) or new_m not in (0, 1) or not 0 <= after < size:
            raise ValueError("invalid failure transition")
        table.append(a+2*new_m+4*after)
    return table


def decoded(rule, node, goal):
    """A node consists of global state and the next local value to request."""
    entry = rule[2*node+goal]
    return entry & 1, entry//2


def sink(rule, start=None):
    """A minimum-cardinality forward cone is a closed strongly connected set."""
    def forward(start):
        seen, pending = {start}, [start]
        while pending:
            s = pending.pop()
            for g in (0, 1):
                _, t = decoded(rule, s, g)
                if t not in seen:
                    pending.append(t)
                    seen.add(t)
        return seen

    nodes = range(len(rule)//2) if start is None else sorted(forward(start))
    return min((forward(i) for i in nodes), key=len)


def monochromatic(rule, component, g):
    current = min(component)
    path, seen = [], {}
    while current not in seen:
        seen[current] = len(path)
        path.append(current)
        _, current = decoded(rule, current, g)
    return path[seen[current]:]


def change(rule, s, g, r):
    a, target = decoded(rule, s, g)
    z = (1-a) ^ (r*g)
    return (1-2*z)*((target & 1)-(s & 1))


def steer(rule, component, loop, goal, reachable_only=False):
    """Take a shortest path to the selected cycle, then circulate in it."""
    route = {s: goal for s in loop}
    queue = deque(loop)
    reverse = {s: [] for s in component}
    for s in sorted(component):
        for g in (0, 1):
            reverse[decoded(rule, s, g)[1]].append((s, g))
    while queue:
        x = queue.popleft()
        for s, g in reverse[x]:
            if s not in route:
                queue.append(s)
                route[s] = g
    if not reachable_only and len(route) != len(component):
        raise ValueError("cycle unreachable")
    return route


def adversary(rule, initial_q=None):
    """Return actual body/goal questions with a nonempty, repeatable mistake loop."""
    n = len(rule)//4
    if not n or len(rule) != 4*n or not all(type(x) is int and 0 <= x < 4*n for x in rule):
        raise ValueError("invalid anonymous learner")
    if initial_q is not None and (type(initial_q) is not int or not 0 <= initial_q < n):
        raise ValueError("invalid initial shared state")
    start = None if initial_q is None else 2*initial_q
    component = sink(rule, start)
    loops = [monochromatic(rule, component, g) for g in (0, 1)]
    drift = [sum(change(rule, s, g, 0) for s in path) for g, path in enumerate(loops)]
    if 0 in drift:
        g = drift.index(0)
        relation, node = 0, loops[g][0]
        positive = negative = steer(rule, component, loops[g], g)
    else:
        relation = int(drift[0]*drift[1] > 0)
        node = min(component)
        routes = [steer(rule, component, path, g) for g, path in enumerate(loops)]
        positive, negative = routes if drift[0] > 0 else routes[::-1]
    if start is not None:
        node = start
    initial = node
    approach = steer(rule, range(2*n), sorted(component), 0, reachable_only=True)
    entry = baseline = None
    ones = [n, n]
    since, word = {}, []
    low = high = 0
    while (node, *ones) not in since:
        balance = ones[0]-ones[1]
        low, high = min(low, balance), max(high, balance)
        if node in component:
            if entry is None:
                entry, baseline = len(word), balance
            since[node, *ones] = len(word)
            g = (positive if balance <= baseline else negative)[node]
        else:
            g = approach[node]
        command, target = decoded(rule, node, g)
        z = (1-command) ^ (relation*g)
        m = node % 2
        # Class z has 2n actual bodies. The first ones[z] of these have code 1.
        index = ones[z]-m
        if not 0 <= index < 2*n:
            raise ValueError("requested local value exhausted")
        word.append([2*n*z+index, g])
        ones[z] += target % 2 - m
        node = target
    offset = since[node, *ones]
    h = len(component)
    if (entry+h > 2*n or max(-low, high) >= entry+h
            or len(word) > entry+h*(2*h-1)):
        raise ValueError("bounded-walk invariant violated")
    return dict(states=n, initial=initial//2, reference=relation, sink=h, drift=drift,
                entry=entry, range=[low, high], prefix=word[:offset], cycle=word[offset:])


def stress(size, kind):
    def update(q, m, g):
        if kind == "no-write":
            return 0, m, q
        if kind == "toggle":
            return 0, 1-m, q
        if kind == "copy":
            return m, 1-m, (q+1) % size
        if kind == "invert":
            return m ^ g, 1-m, (q+1-2*g) % size
        raise ValueError("unknown stress")
    return machine(size, update)


def random_table(n, seed):
    def entry(i):
        # Deliberately avoid immediate self-loops in this stress panel.
        value = int.from_bytes(sha256(f"{n}:{seed}:{i}".encode()).digest(), "big")
        target = value % (2*n-1)
        return 2*(target+int(target >= i//2))+(value//(2*n-1)) % 2
    return [entry(i) for i in range(4*n)]


def prior_one_bit():
    from .one_bit_repair import WINNER, digits
    table = digits(*WINNER)

    def update(q, m, g):
        position = 2*m+g
        a = q >> position & 1
        d = table[8*(q >> 4)+4*g+2*m+a]
        return a, m ^ (d & 1), q ^ ((d >> 1 & 1) << position) ^ ((d >> 2) << 4)
    return machine(32, update)


def prior_two_bits():
    def update(q, m, g):
        guess, flag = divmod(q >> 4, 2)
        pos = 2*m+g
        a = q >> pos & 1
        y = (1-a) ^ (guess*g)
        if m == y:
            return a, m, q ^ (1 << pos)
        if not g:
            return a, 1-m, q
        if not flag:
            return a, 1-m, q ^ 16
        return a, m, q ^ 48 ^ (1 << pos)
    return machine(64, update)


def cases(plan):
    for seed, size in product(plan["seeds"], plan["sizes"]):
        yield ["seed", seed, size], random_table(size, seed)
    for kind, size in product(("no-write", "toggle", "copy", "invert"), plan["sizes"]):
        yield [kind, size], stress(size, kind)
    yield ["learned-decoder", 1], prior_one_bit()
    yield ["learned-decoder", 2], prior_two_bits()


def study(plan, **_):
    from .anonymous_capacity import capacity_checks, small_controller_checks
    extension = Path(__file__).resolve().parents[1]/"experiments/blank-memory.json"
    counterexamples = [dict(name=name, rule=table, evidence=adversary(table))
                       for name, table in cases(plan)]
    check_replay(len(counterexamples), 98, "stress domain")
    return dict(counterexamples=counterexamples, small=small_controller_checks(),
                blank_protocol=sha256(extension.read_bytes()).hexdigest(),
                capacity=capacity_checks())

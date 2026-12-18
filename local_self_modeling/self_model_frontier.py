"""Clock-free deterministic controllers for a charge-limited repeated observation."""
from itertools import combinations, product


def minimum(capacity, errors, reset, horizon):
    """Enumerate partial Moore tables, starting at state 0. -1/-2 are frozen answers."""
    if capacity < 1 or errors < 0 or horizon < 0:
        raise ValueError("positive capacity and nonnegative budgets required")
    reads = 2*errors + 1
    if (not reset and capacity < reads) or horizon < reads + (reads-1)//capacity:
        return None
    # Each reachable history carries remaining fault budgets for both hypotheses.
    # Negative means that hypothesis no longer explains the history.
    def search(rows, pending, limit):
        while pending:
            node, charge, k0, k1, left = pending[-1]
            pending = pending[:-1]
            if node < 0:
                if (node == -1 and k1 >= 0) or (node == -2 and k0 >= 0):
                    return None
                continue
            if left <= 0:
                return None
            if min(k0, k1) >= 0:
                need = k0+k1+1
                if need > charge and not reset:
                    return None
                if need + max(0, (need-charge+capacity-1)//capacity) > left:
                    return None
            row = rows[node]
            if row is None:
                for arity in ([2] if charge else []) + ([1] if reset else []):
                    # Introduce fresh labels only on first reference, in edge order.
                    for targets in options(arity, len(rows), limit):
                        size = max(len(rows), max(targets)+1)
                        table = rows + [None]*(size-len(rows))
                        table[node] = targets
                        found = search(table, pending+[(node, charge, k0, k1, left)], limit)
                        if found is not None:
                            return found
                return None
            if len(row) == 1:
                pending = pending + [(row[0], capacity, k0, k1, left-1)]
            elif charge == 0:
                return None
            else:
                for report, target in enumerate(row):
                    a, b = k0-report, k1-(1-report)
                    if max(a, b) >= 0:
                        pending = pending + [(target, charge-1, a, b, left-1)]
        return rows

    # Full binary decision tree upper bound, inserting a refill before every depleted read.
    for n in range(1, 2**(reads+1)):
        solution = search([None], [(0, capacity, errors, errors, horizon)], n)
        if solution is not None:
            return solution
    raise ValueError("feasible decision tree missing")


def options(arity, used, limit):
    if arity == 0:
        yield ()
        return
    for target in range(-2, min(used+1, limit)):
        for suffix in options(arity-1, max(used, target+1), limit):
            yield (target,) + suffix


def replay(rows, capacity, errors, reset, horizon):
    """Directly inject every error subset on the read clock, then present both goals."""
    worst = 0
    for count in range(errors+1):
        for flips in combinations(range(horizon), count):
            for bit, goal in product(range(2), repeat=2):
                node, charge, reads, time = 0, capacity, 0, 0
                while node >= 0:
                    if time >= horizon:
                        raise ValueError("deadline missed")
                    row = rows[node]
                    if len(row) == 1 and reset:
                        charge, node = capacity, row[0]
                    elif len(row) == 2 and charge:
                        node = row[bit ^ (reads in flips)]
                        reads += 1
                        charge -= 1
                    else:
                        raise ValueError("illegal probe")
                    time += 1
                if (goal ^ (-node-1)) ^ bit != goal:
                    raise ValueError("wrong action")
                worst = max(time, worst)
    return worst


def study(plan, **_):
    cfg = plan["self-model-frontier"]
    records = []
    for c, f, r, h in product(cfg["charges"], cfg["errors"], cfg["reset"], cfg["horizons"]):
        rows = minimum(c, f, r, h)
        worst = replay(rows, c, f, r, h) if rows else None
        records.append(dict(capacity=c, errors=f, reset=r, horizon=h,
                            states=len(rows)+2 if rows else None, table=rows, worst=worst))
    return records

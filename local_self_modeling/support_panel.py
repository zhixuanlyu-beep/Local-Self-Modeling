"""Fast exhaustive panel for f <= 1, binary one- or two-state machines.

The live candidates are kept in their original relative order even when two
successors coincide. A bit in a mask indicates that a candidate spent its error.
Support-only observations group compatible masks WITHOUT taking marginal maxima.
"""
from collections import defaultdict
from functools import cache
from itertools import combinations, product

from .support_game import solve, replay_policy
from .irreversible_certification import certificate


def catalogue():
    """Keep first representative in table order, quotienting by depth-three behavior."""
    def signature(table, q):
        t, e = table
        level = [q]
        bits = []
        for _ in range(3):
            indices = [2*s+a for s in level for a in (0, 1)]
            bits.extend(e[j] for j in indices)
            level = [t[j] for j in indices]
        return tuple(bits)

    seen = {}
    for v in product((0, 1), repeat=8):
        table = v[:4], v[4:]
        seen.setdefault(signature(table, 0), table)
    ids = {sig: i for i, sig in enumerate(seen)}
    moves = []
    sizes = []
    laws = []
    for t, e in seen.values():
        row = tuple((ids[signature((t, e), t[a])], e[a]) for a in (0, 1))
        moves.append(row)
        sizes.append(1 if all(i == len(moves)-1 for i, _ in row) else 2)
        laws.append((t, e, 0))
    return laws, sizes, moves


@cache
def feedback(bits, masks, reduced):
    groups = defaultdict(set)
    for spent, report in product(masks, (0, 1)):
        survivors = []
        new = 0
        for i, truth in enumerate(bits):
            used = (spent >> i) & 1
            if used and truth != report:
                continue
            new |= (used or truth != report) << len(survivors)
            survivors.append(i)
        if survivors:
            groups[tuple(survivors), None if reduced else report].add(new)
    return tuple((ids, tuple(sorted(next_masks)), all(bits[i] for i in ids))
                 for (ids, _), next_masks in groups.items())


class Panel:
    """Memoize strict-subset subgames. Iterate the remaining cyclic game exactly."""
    def __init__(self, moves, width, reduced):
        if width not in (1, 2):
            raise ValueError("panel only supports the single and double letter menus")
        self.moves, self.width, self.reduced = moves, width, reduced
        self.smaller = {}

    def depth(self, laws, errors):
        if errors not in (0, 1):
            raise ValueError("panel only supports zero or one error")
        initial = 0 if errors else (1 << len(laws))-1
        return self._solve((laws, (initial,), -1))

    def _solve(self, root):
        if root in self.smaller:
            return self.smaller[root]
        todo = [root]
        numbers = {root: 1}
        # Summarize all exits to smaller supports by their worst cost.
        # 0 denotes immediate success, None denotes an unsolvable exit.
        options = []
        for node in todo:
            ids, masks, prev = node
            row = []
            for a in (0, 1):
                can_finish = self.width == 1 or a == prev
                target = -1 if self.width == 1 else a
                next_ids, bits = zip(*(self.moves[i][a] for i in ids))
                fixed = 0
                pending = []
                for positions, after, success in feedback(bits, masks, self.reduced):
                    if can_finish and success:
                        continue
                    if len(positions) < len(ids):
                        key = (tuple(next_ids[i] for i in positions), after, target)
                        value = self._solve(key)
                        if value is None:
                            fixed = None
                            break
                        fixed = max(fixed, value)
                    else:
                        child = (next_ids, after, target)
                        if child not in numbers:
                            numbers[child] = len(numbers)+1
                            todo.append(child)
                        pending.append(numbers[child])
                if fixed is not None:
                    row.append((fixed, pending))
            options.append(row)
        # Relax until costs stop decreasing. An unresolved cycle never justifies
        # termination. Fixed exits need not have the same rank.
        values = [None]*(len(todo)+1)
        changed = True
        while changed:
            changed = False
            for i, row in enumerate(options, 1):
                for value, children in row:
                    for j in children:
                        if values[j] is None:
                            break
                        value = max(value, values[j])
                    else:
                        if values[i] is None or value+1 < values[i]:
                            values[i] = value+1
                            changed = True
        if len(root[0]) <= 2:
            for i, node in enumerate(todo, 1):
                self.smaller[node] = values[i]
        return values[1]


def choices(sizes, n):
    if n == 3:
        yield from combinations(range(len(sizes)), 3)
        return
    # Enumerate by the number and IDs of one-state laws, then the two-state IDs.
    one = [i for i, v in enumerate(sizes) if v == 1]
    two = [i for i, v in enumerate(sizes) if v == 2]
    for k in (2, 3, 4):
        for group in combinations(one, k):
            for rest in combinations(two, 4-k):
                yield tuple(sorted(group + rest))


def panel(settings):
    """Audit all raw and projected costs. Byte zero encodes impossibility."""
    width, errors = settings
    laws, sizes, moves = catalogue()
    menu = [(a,)*width for a in range(2)]
    raw, projected = [Panel(moves, width, mode) for mode in (False, True)]
    pairs = {}
    for ids in combinations(range(len(laws)), 2):
        cost = raw.depth(ids, errors)
        check = certificate([laws[i] for i in ids], menu, errors)["depth"]
        if check != cost or projected.depth(ids, errors) != cost:
            raise ValueError(f"two-law mismatch at {ids}")
        pairs[ids] = cost
    result = {"pairs": bytes(x or 0 for x in pairs.values()).hex()}
    for n in ((3, 4) if errors else (3,)):
        rows = bytearray()
        counts, first = defaultdict(int), {}
        sample_count = 0
        for idx, ids in enumerate(choices(sizes, n)):
            direct = raw.depth(ids, errors)
            subset = projected.depth(ids, errors)
            rows.extend((direct or 0, subset or 0))
            pair_values = [pairs[p] for p in combinations(ids, 2)]
            if None in pair_values:
                if direct is not None:
                    raise ValueError("a losing subgame cannot be part of a winning game")
                category = "pair_loss"
            elif direct is None:
                category = "joint_loss_only"
            elif direct > max(pair_values):
                category = "joint_slower"
            elif direct == max(pair_values):
                category = "pair_bound_tight"
            else:
                raise ValueError("joint game below a pair lower bound")
            counts[category] += 1
            tags = [category]
            if direct != subset:
                if direct is None or (subset is not None and subset < direct):
                    raise ValueError("less information cannot improve the optimum")
                tags.append("projection_loss" if subset is None else "projection_slower")
                counts[tags[-1]] += 1
            for key in tags:
                order = (sum(sizes[i] for i in ids), ids)
                if key not in first or order < first[key]["order"]:
                    first[key] = dict(order=order, row=idx, pair_depths=pair_values,
                                      raw=direct, projected=subset)
            if idx % 997 == 0:
                sample_count += 1
                machines = [laws[i] for i in ids]
                for reduced, value in enumerate((direct, subset)):
                    check = solve(machines, menu, errors, reduced=bool(reduced))
                    if value != check["depth"]:
                        raise ValueError(f"reference game mismatch at {ids}")
                    if value is not None:
                        replay_policy(machines, menu, errors, check, reduced=bool(reduced))
        result[str(n)] = dict(rows=len(rows)//2, depths=rows.hex(), counts=counts,
                              first=first, reference_sample=sample_count)
    return f"length_{width}_errors_{errors}", result

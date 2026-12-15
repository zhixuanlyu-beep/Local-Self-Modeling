"""Exact input/output identifiability and control under hidden transition laws."""
from argparse import ArgumentParser
from functools import cache
from itertools import combinations, product
import json
from pathlib import Path

AB = (0, 1)
WORLDS = tuple(product(AB, repeat=9))
BY_LENGTH = {d: tuple(product(AB, repeat=d)) for d in range(1, 5)}
WORDS = sum(BY_LENGTH.values(), ())
PROBES = WORDS[:14]


def trace(w, word):
    q = w[8]
    out = []
    for a in word:
        i = 2 * q + a
        out.append(w[i + 4])
        q = w[i]
    return tuple(out)


def equivalent(x, y):
    seen = set()
    todo = [(x[8], y[8])]
    while todo:
        s, t = todo.pop()
        if (s, t) in seen:
            continue
        seen.add((s, t))
        for u in AB:
            a, b = 2*s+u, 2*t+u
            if x[a+4] != y[b+4]:
                return False
            todo.append((x[a], y[b]))
    return True


def partition(worlds, words):
    groups = {}
    for w in worlds:
        groups.setdefault(tuple(trace(w, p) for p in words), []).append(w)
    return groups


def conflicts(groups, d):
    count = 0
    witness = None
    for a, b in combinations(BY_LENGTH[d], 2):
        for receipt, worlds in groups.items():
            lhs = rhs = None
            for w in worlds:
                outcomes = trace(w, a)[-1], trace(w, b)[-1]
                if outcomes == (1, 0):
                    lhs = w
                elif outcomes == (0, 1):
                    rhs = w
                if lhs is not None and rhs is not None:
                    count += 1
                    if witness is None:
                        witness = dict(first=a, second=b, first_only=lhs, second_only=rhs,
                                       common_observations=receipt)
                    break
    return dict(class_menu_conflicts=count, example=witness)


def budgets(representatives, charge):
    rows = tuple(tuple(trace(w, p) for p in PROBES) for w in representatives)
    costs = tuple(map(charge, PROBES))
    n = len(rows)
    all_mask = (1 << n) - 1
    columns = tuple(zip(*rows))
    masks = []
    covered = []
    for col in columns:
        groups = {}
        for i, ans in enumerate(col):
            groups[ans] = groups.get(ans, 0) | 1 << i
        masks.append(tuple(groups.values()))
        covered.append(sum(1 << k for k, (i, j) in enumerate(combinations(range(n), 2))
                           if col[i] != col[j]))
    required = (1 << (n * (n - 1) // 2)) - 1
    fixed_cost = sum(costs) + 1
    fixed_probes = None
    for flags in range(1 << len(PROBES)):
        picked = [i for i in range(len(PROBES)) if flags & (1 << i)]
        cost = sum(costs[i] for i in picked)
        if cost >= fixed_cost:
            continue
        cover = 0
        for i in picked:
            cover |= covered[i]
        if cover == required:
            fixed_cost, fixed_probes = cost, [PROBES[i] for i in picked]

    @cache
    def best(mask):
        if mask.bit_count() == 1:
            return 0
        return min(costs[i] + max(best(child) for child in children)
                   for i, groups in enumerate(masks)
                   if len(children := [g & mask for g in groups if g & mask]) > 1)

    # Independent representation: filter ordinary rows by observed answer.
    @cache
    def feasible(candidates, left):
        if len(candidates) == 1:
            return True
        for i, price in enumerate(costs):
            if price > left:
                continue
            answers = set(row[i] for row in candidates)
            if len(answers) > 1 and all(
                feasible(tuple(row for row in candidates if row[i] == a), left-price)
                for a in answers
            ):
                return True
        return False

    adaptive = best(all_mask)
    if feasible(rows, adaptive-1) or not feasible(rows, adaptive):
        raise AssertionError("independent adaptive budget check disagrees")
    return dict(fixed=fixed_cost, fixed_words=fixed_probes, adaptive=adaptive)


def study():
    levels = {d: partition(WORLDS, WORDS[:2**(d+1)-2]) for d in range(1, 5)}
    signature = {w: k for k, group in enumerate(levels[3].values()) for w in group}
    for x, y in combinations(WORLDS, 2):
        if equivalent(x, y) != (signature[x] == signature[y]):
            raise AssertionError("product equivalence disagrees with trace partition")
    representatives = [ws[0] for ws in levels[3].values()]
    return dict(worlds=len(WORLDS), observation_partitions={d: len(g) for d, g in levels.items()},
                equivalent_pairs_checked=len(WORLDS)*(len(WORLDS)-1)//2,
                goal_conflicts={c: {d: conflicts(levels[c], d) for d in range(2, 5)}
                                for c in range(1, 4)},
                reset_trials=budgets(representatives, lambda _: 1),
                total_commands=budgets(representatives, len))


def render():
    return json.dumps(study(), indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    p = ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = p.parse_args()
    path = Path(__file__).resolve().parents[1] / "results/composition-mechanism-capacity.json"
    data = render()
    if args.verify:
        if path.read_text() != data:
            raise SystemExit("replay mismatch")
        print("Verified unknown-law mechanism capacity results")
    else:
        path.write_text(data)

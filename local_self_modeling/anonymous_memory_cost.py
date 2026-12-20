"""A bounded-rank test for the cost of a five-state controller on three bodies."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
from pathlib import Path

from .anonymous_capacity import ranks, strikes
from .anonymous_exact import evaluate, expand
from .anonymous_general_extension import SIGNS, dimacs, normalize, rows, shared
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT/"experiments/anonymous-memory-cost-checks.json"
CASES = tuple(((a, 3-a, 0, 0), r) for a, r in product((1, 2), SIGNS))


def clauses(size, budget):
    """Each level variable asserts that a configuration has height at least j."""
    if type(budget) is not int or budget < 1 or type(size) is not int or size < 5:
        raise ValueError("expected at least five states and a positive budget")
    choices = rows(size, 0)
    yield from shared(choices)
    offset = sum(map(len, choices))
    for counts, r in CASES:
        levels = {}
        for state in product(range(size), *(range(n+1) for n in counts)):
            levels[state] = list(range(offset+1, offset+budget+1))
            offset += budget
            current = levels[state]
            for j in range(1, budget):
                yield [-current[j], current[j-1]]
        for state, source in levels.items():
            q, *ones = state
            for i, m, g in product(SIGNS, repeat=3):
                if not (ones[i] if m else counts[i]-ones[i]):
                    continue
                for code, selector in choices[4*q+2*m+g].items():
                    if code % 2 == i ^ (g*r):
                        continue
                    after = ones.copy()
                    after[i] += code//2 % 2-m
                    target = levels[code//4, *after]
                    yield [-selector, source[0]]
                    yield [-selector, -target[-1]]
                    for j in range(1, budget):
                        yield [-selector, -target[j-1], source[j]]


def generate(target=None):
    return dict(states=5, budget=9, **dimacs(clauses(5, 9), target))


def check_positive(rule, budget):
    """Exhibit the complete unary assignment for one normalized feasible control."""
    sign, table = normalize(rule)
    if sign:
        raise ValueError("control needs sign zero")
    size = len(table)//4
    values = [False]
    for d, opts in zip(table, rows(size, 0), strict=True):
        values.extend(x == d for x in opts)
    for counts, r in CASES:
        for _, height in sorted(ranks(table, counts, r).items()):
            if height is None:
                raise ValueError("cyclic control")
            values.extend(j <= height for j in range(1, budget+1))
    for row in clauses(size, budget):
        if not any(values[abs(x)] == (x > 0) for x in row):
            raise ValueError(f"rank assignment violates clause {row}")
    return len(values)-1


def controls(spec):
    tables = [(2, 2, spec["two"]), (3, 2, strikes(2)), (3, 3, spec["five"]),
              (3, 3, strikes(3)), (3, 3, expand(dict(slots=spec["six_slots"]))),
              (3, 3, expand(dict(slots=spec["seven_mistakes"])))]
    result = []
    for (n, k, rule), cost in zip(tables, (4, 7, 10, 9, 8, 7), strict=True):
        data = evaluate(rule, n, k)
        if data["maximum"] != cost:
            raise ValueError("cost disagreement")
        entry = dict(states=len(rule)//4, rule=rule, **data)
        if n == k == 3 and len(rule) <= 24:
            entry["model_size"] = check_positive(rule, cost)
        result.append(entry)
    return result


def study(plan, **_):
    raw = CHECKS.read_bytes()
    spec = read_json(raw)
    formula = generate()
    if [x["formula"] for x in spec["cases"]] != [formula]:
        raise ValueError("bounded-rank formula drift")
    return dict(checks=sha256(raw).hexdigest(), formula=formula,
                controls=controls(spec["tables"]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("wb") as out:
        print(generate(out))

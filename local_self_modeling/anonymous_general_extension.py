"""Unrestricted failure tables, both decoder signs and all relevant small worlds."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from math import comb, prod
from pathlib import Path
from tempfile import TemporaryFile

from .anonymous_capacity import ranks, strikes
from .anonymous_exact import evaluate
from .anonymous_ramp import slots
from .validation import read_json, read_validation

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT/"experiments/anonymous-general-extension-checks.json"
SIGNS = (0, 1)
SMALL = ROOT/"results/anonymous-exact.json.gz"


def population_cases():
    for a, d, r in product((1, 2), SIGNS, SIGNS):
        yield (a, 3-a, d, 1-d), r
    # The smaller instances can be embedded by supplying unqueried bodies.
    for r in SIGNS:
        yield (1, 1, 0, 0), r
        for a in (1, 2):
            yield (a, 3-a, 0, 0), r
            yield (1, 1, a-1, 2-a), r


def rows(size, sign):
    """Each option is an encoded (shared target, write, prediction) and a variable."""
    selectors = []
    v = 0
    for q, m, g in product(range(size), SIGNS, SIGNS):
        row = {}
        for a, dest, b in product(SIGNS, range(size), SIGNS):
            if q == dest and m == b:
                continue
            if q < 2 and a != m ^ (q*(g ^ sign)):
                continue
            v += 1
            row[4*dest+2*b+a] = v
        selectors.append(row)
    return selectors


def category(index, digit):
    q, dest = index//4, digit//4
    return (2 if dest >= 2 else int(q != dest), (index ^ digit)//2 % 2)


def shared(selectors):
    old = []
    for row in selectors:
        for d, v in row.items():
            dest = d//4
            if dest > 2:
                yield [-v]+[j for s, j in old if s == dest-1]
        yield list(row.values())
        for a, b in combinations(row.values(), 2):
            yield [-a, -b]
        old.extend((d//4, v) for d, v in row.items())

    # A proper closed set would give a finite controller on fewer states.
    for subset in range(1, (1 << (len(selectors)//4))-1):
        yield [v for i, row in enumerate(selectors) if (subset >> (i//4)) & 1
               for d, v in row.items() if not (subset >> (d//4)) & 1]
    for i in (2, 4, 6):
        for d, v in selectors[0].items():
            for other, u in selectors[i].items():
                if category(0, d) > category(i, other):
                    yield [-v, -u]


def graph(selectors, counts, r, offset):
    states = list(product(range(len(selectors)//4), *(range(n+1) for n in counts)))
    precedes = {}
    for x, y in combinations(states, 2):
        offset += 1
        precedes[x, y], precedes[y, x] = offset, -offset
    for x, y, z in combinations(states, 3):
        triangle = [precedes[x, y], precedes[y, z], precedes[z, x]]
        yield triangle
        yield [-lit for lit in triangle]
    for state in states:
        q, *ones = state
        for i, n in enumerate(counts):
            for m in SIGNS:
                if not (ones[i] if m else n-ones[i]):
                    continue
                for g in (SIGNS if i < 2 else (0,)):
                    answer = (i % 2) ^ (r*g)
                    for d, v in selectors[4*q+2*m+g].items():
                        if d % 2 != answer:
                            after = ones.copy()
                            after[i] += d//2 % 2-m
                            yield [-v, precedes[state, (d//4, *after)]]


def clauses(size, sign, cases):
    choices = rows(size, sign)
    yield from shared(choices)
    offset = sum(map(len, choices))
    for counts, r in cases:
        yield from graph(choices, counts, r, offset)
        offset += comb(size*prod(n+1 for n in counts), 2)


def dimacs(constraints, target=None):
    """Stream the DIMACS instance, counting and hashing its exact serialized bytes."""
    largest = total = 0
    digest = sha256()
    with TemporaryFile() as stream:
        for clause in constraints:
            largest = max(largest, max(map(abs, clause)))
            total += 1
            stream.write((" ".join(map(str, clause))+" 0\n").encode("ascii"))
        head = f"p cnf {largest} {total}\n".encode("ascii")
        digest.update(head)
        if target is not None:
            target.write(head)
        stream.seek(0)
        for chunk in iter(lambda: stream.read(1 << 18), b""):
            digest.update(chunk)
            if target is not None:
                target.write(chunk)
    return dict(variables=largest, clauses=total, sha256=digest.hexdigest())


def generate(sign, target=None, size=5, cases=None):
    if sign not in SIGNS:
        raise ValueError("unknown sign")
    if cases is None:
        cases = tuple(population_cases())
    return dict(sign=sign, **dimacs(clauses(size, sign, cases), target))


def normalize(rule):
    """Construct a permitted representative by a bijection of physical histories."""
    if (not rule or len(rule) % 4 or any(type(v) is not int or not 0 <= v < len(rule)
                                       for v in rule)):
        raise ValueError("invalid rule")
    named = []
    for r in SIGNS:
        for q in range(len(rule)//4):
            s = rule[4*q] % 2
            if all(rule[4*q+2*m+g] % 2 == m ^ (r*g) ^ s for m, g in product(SIGNS, repeat=2)):
                named.append((q, s))
                break
        else:
            raise ValueError("missing decoder")

    def variant(u, h):
        # New m = old m xor h. New r = old r xor u. New labels xor h xor s_u.
        names = {named[u][0]: 0, named[1-u][0]: 1}
        order = list(names)
        table = []
        for old in order:
            for m, g in product(SIGNS, repeat=2):
                d = rule[4*old+2*(m ^ h)+g]
                if d//4 not in names:
                    names[d//4] = len(order)
                    order.append(d//4)
                b = (d//2 % 2) ^ h
                a = (d % 2) ^ h ^ named[u][1] ^ (u*g)
                table.append(4*names[d//4]+2*b+a)
        if len(table) != len(rule):
            raise ValueError("proper closed set")
        return tuple(table)

    normalized = min((variant(u, h) for u, h in product(SIGNS, repeat=2)),
                     key=lambda t: (category(0, t[0]), t))
    return named[0][1] ^ named[1][1], normalized


def assignment(rule, sign, cases):
    """A complete model for a feasible normalized table, including every order bit."""
    chosen = [False]
    for d, row in zip(rule, rows(len(rule)//4, sign), strict=True):
        if d not in row:
            raise ValueError("forbidden transition")
        chosen.extend(d == code for code in row)
    for counts, r in cases:
        lengths = ranks(rule, counts, r)
        if None in lengths.values():
            raise ValueError("cycle in positive control")
        keys = [(-lengths[s], s) for s in sorted(lengths)]
        chosen.extend(a < b for a, b in combinations(keys, 2))
    return chosen


def positive(rule, cases, constraints=None):
    sign, witness = normalize(rule)
    values = assignment(witness, sign, cases)
    if constraints is None:
        constraints = clauses(len(rule)//4, sign, cases)
    for clause in constraints:
        if not any(values[abs(x)] == (x > 0) for x in clause):
            raise ValueError(f"positive control excluded at {clause}")
    return witness


def controls():
    """Check every old three-state solution and its reduction, plus larger cases."""
    from .anonymous_exact import expand
    small = ((1, 1, 0, 0), 0), ((1, 1, 0, 0), 1)
    pool = read_validation(SMALL)["result"]
    candidates = [tuple(x["rule"]) for x in pool["scan"]["survivors"]]
    unique = Counter(normalize(rule) for rule in candidates)
    survivors = set(candidates)
    summary = []
    for s in SIGNS:
        formula = list(clauses(3, s, small))
        multiplicity = Counter()
        for (sign, witness), n in unique.items():
            if sign != s:
                continue
            if witness not in survivors or positive(witness, small, formula) != witness:
                raise ValueError("invalid normalized survivor")
            multiplicity[n] += 1
        summary.append(dict(sign=s, multiplicity=[list(p) for p in sorted(multiplicity.items())]))
    cases = tuple(population_cases())
    full = tuple(((a, 4-a, 0, 0), r) for a, r in product((1, 2, 3), SIGNS))
    check = tuple(((a, 3-a, 0, 0), r) for a, r in product((1, 2), SIGNS))
    controls = []
    for rule, tests, n, k in (([6, 14, 5, 13, 6, 11, 5, 8, 10, 17, 9, 18, 1, 14, 2, 13,
                                2, 18, 1, 17], check, 3, 3),
                              (strikes(3), cases, 4, 3), (expand(dict(slots=slots(4))), full, 4, 4)):
        witness = positive(rule, tests)
        out = evaluate(witness, n, k)
        if out["maximum"] is None:
            raise ValueError("positive control did not survive replay")
        controls.append(dict(states=len(rule)//4, rule=witness, **out))
    return dict(small=summary, positive=controls, extra=evaluate(controls[0]["rule"], 4, 3))



def study(plan, **_):
    spec = read_json(CHECKS.read_bytes())
    formulas = [generate(s) for s in SIGNS]
    if formulas != [c["formula"] for c in spec["cases"]]:
        raise ValueError("four-body formula drift")
    data = controls()
    if (data["small"] != [dict(sign=s, multiplicity=[[2, 46], [4, 586]]) for s in SIGNS]
            or [t["maximum"] for t in data["positive"]] != [10, 10, 18]
            or not data["extra"].get("cycle")):
        raise ValueError("unexpected control")
    return dict(checks=sha256(CHECKS.read_bytes()).hexdigest(), formulas=formulas,
                worlds=len(tuple(population_cases())), **data)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("sign", type=int, choices=SIGNS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("wb") as out:
        print(generate(args.sign, out))


if __name__ == "__main__":
    main()

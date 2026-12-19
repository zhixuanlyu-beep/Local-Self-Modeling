"""Check an LRAT refutation of the four-state, three-representative problem.

No SAT package is needed. The proof uses addition only, with unit hints.
Use --dimacs for an independent LRAT checker.
"""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations, product
import lzma
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROOF = ROOT/"results/certificates/anonymous-four-by-three.lrat.xz"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def formula():
    """One rule for all environments. Order variables are private to a world."""
    variables = 0
    clauses, selectors, prior_two = [], [], []
    for q, m, g in product(range(4), range(2), range(2)):
        row = {}
        for a, after, b in product(range(2), range(4), range(2)):
            if (after, b) == (q, m):
                continue
            if q < 2 and a != m ^ (q*g):
                continue
            variables += 1
            row[a, after, b] = variables
            if q < 2 and after == 3:
                clauses.append([-variables]+prior_two)
        choices = list(row.values())
        clauses.append(choices)
        clauses.extend([-x, -y] for x, y in combinations(choices, 2))
        prior_two.extend(v for (_, after, _), v in row.items() if after == 2)
        selectors.append(row)

    for zeros, r in product((1, 2), range(2)):
        counts = (zeros, 3-zeros)
        configs = list(product(range(4), range(zeros+1), range(4-zeros)))
        precedes = {}
        for s, t in combinations(configs, 2):
            variables += 1
            precedes[s, t], precedes[t, s] = variables, -variables
        for x, y, z in combinations(configs, 3):
            # Forbid both orientations of a directed triangle in the tournament.
            triangle = [precedes[x, y], precedes[y, z], precedes[z, x]]
            clauses.extend((triangle, [-v for v in triangle]))
        for source in configs:
            q, *ones = source
            for label, m, g in product(range(2), repeat=3):
                if not (ones[label] if m else counts[label]-ones[label]):
                    continue
                correct = label ^ (g*r)
                for (a, after, b), choice in selectors[4*q+2*m+g].items():
                    if a == correct:
                        continue
                    updated = ones.copy()
                    updated[label] += b-m
                    target = after, *updated
                    clauses.append([-choice, precedes[source, target]])
    return variables, clauses


def dimacs(nvars, clauses):
    header = f"p cnf {nvars} {len(clauses)}\n"
    return (header+"".join(" ".join(map(str, c))+" 0\n" for c in clauses)).encode()


def checker(nvars, clauses, lines):
    """Each added clause must follow by unit propagation from its negation."""
    db = [None, *clauses]
    complete = False
    edges = 0
    for line in lines:
        parts = list(map(int, line.split()))
        require(not complete and parts and parts[0] == len(db), "addition index")
        stop = parts.index(0, 1)
        require(stop+2 < len(parts) and parts[-1] == 0, "incomplete addition")
        lemma = parts[1:stop]
        require(all(0 < abs(x) <= nvars for x in lemma), "unknown variable")
        false = set(lemma)
        require(all(-x not in false for x in false), "tautological lemma")
        for j in range(stop+1, len(parts)-1):
            ref = parts[j]
            require(0 < ref < len(db), "missing reason")
            edges += 1
            unit = 0
            for lit in db[ref]:
                if lit not in false:
                    require(unit == 0 and -lit not in false, "reason not unit or conflicting")
                    unit = lit
            if j == len(parts)-2:
                require(unit == 0, "final reason is not a contradiction")
            else:
                require(unit != 0, "premature conflict")
                false.add(-unit)
        db.append(lemma)
        complete = not lemma
    require(complete, "no empty clause")
    return len(db)-1-len(clauses), edges


def audit(path=PROOF):
    variables, clauses = formula()
    with lzma.open(path, "rb") as stream:
        additions, hints = checker(variables, clauses, stream)
    return dict(variables=variables, clauses=len(clauses), additions=additions,
                hints=hints, formula=sha256(dimacs(variables, clauses)).hexdigest(),
                proof=sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--proof", type=Path, default=PROOF)
    parser.add_argument("--dimacs", type=Path)
    args = parser.parse_args()
    if args.dimacs:
        args.dimacs.write_bytes(dimacs(*formula()))
    print(audit(args.proof))

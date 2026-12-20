"""Independent rank-CNF generator and indexed-world check for the memory tradeoff."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import gzip
import json

if __package__:
    from . import audit_anonymous_general as base, anonymous_refutations as proofs
else:
    import audit_anonymous_general as base
    import anonymous_refutations as proofs

ROOT = Path(__file__).resolve().parents[1]
require = base.require


def literals():
    # For each relation and label split there are exactly 30 configurations.
    choices = []
    yield from base.rule_constraints(0, choices)
    for scenario in range(4):
        zeros = 1+scenario//2
        relation = scenario % 2
        step = (4-zeros, 1)
        offset = 288+270*scenario

        def level(v, t):
            return offset+9*v+t

        for state in range(30):
            for t in range(2, 10):
                yield [-level(state, t), level(state, t-1)]
        for state in range(30):
            q, rem = divmod(state, 6)
            ones = divmod(rem, step[0])
            for label, count in enumerate((zeros, 3-zeros)):
                for slot in range(4):
                    old, goal = divmod(slot, 2)
                    present = ones[label] if old else count-ones[label]
                    if not present:
                        continue
                    answer = (label+goal*relation) % 2
                    for digit, x in choices[4*q+slot]:
                        if digit % 2 == answer:
                            continue
                        new_q, instruction = divmod(digit, 4)
                        dest = 6*new_q+rem+step[label]*(instruction//2-old)
                        require(0 <= dest < 30 and dest != state, "bad successor")
                        yield [-x, level(state, 1)]
                        yield [-x, -level(dest, 9)]
                        for j in range(1, 9):
                            yield [-x, -level(dest, j), level(state, j+1)]


def independent(index=0, output=None):
    require(index == 0, "unexpected case")
    raw = ("p cnf 1368 43656\n"+"".join(" ".join(map(str, row))+" 0\n" for row in literals()))
    encoded = raw.encode("ascii")
    require(encoded.count(b"\n") == 43657, "clause count")
    if output is not None:
        output.write(encoded)
    return dict(states=5, budget=9, variables=1368, clauses=43656, sha256=sha256(encoded).hexdigest())


def orientation(slots):
    # Predict m xor d and write m xor f. In this encoding m=1 toggles both low bits.
    return [slots[2*q+g] ^ (3*m)
            for q in range(len(slots)//2) for m in (0, 1) for g in (0, 1)]


def audit(dimacs=None, archive=None, regenerate=False):
    raw = (ROOT/"experiments/anonymous-memory-cost-checks.json").read_bytes()
    spec = json.loads(raw)
    proofs.manifest(spec, ["three-body/budget-nine"])
    with gzip.open(ROOT/"results/anonymous-memory-cost.json.gz") as source:
        data = json.load(source)["result"]
    require(data["checks"] == sha256(raw).hexdigest(), "manifest drift")
    if dimacs:
        with dimacs.open("wb") as out:
            header = independent(output=out)
    else:
        header = independent()
    require(header == data["formula"] == spec["cases"][0]["formula"], "formula disagreement")
    require(base.audit_anonymous_order.audit() == spec["four_state"], "four-state premise")
    tables = spec["tables"]
    expected = [(3, 2, 2, 4), (4, 3, 2, 7), (5, 3, 3, 10), (6, 3, 3, 9),
                (6, 3, 3, 8), (24, 3, 3, 7)]
    for row, target in zip(data["controls"], expected, strict=True):
        require((row["states"], row["n"], row["k"], row["maximum"]) == target, "wrong case")
        base.witness(row)
        require(base.indexed(row["rule"], row["n"], row["k"]) == row["maximum"], "indexed cost")
    controls = data["controls"]
    for i, key in ((0, "two"), (2, "five"), (4, "six_slots"), (5, "seven_mistakes")):
        table = tables[key]
        require(controls[i]["rule"] == (table if i < 4 else orientation(table)), "table drift")
    print("Verified four-state LRAT, the bounded-rank formula and six physical cost controls.")
    if archive is not None or regenerate:
        proofs.replay(spec["cases"], independent, archive, regenerate)
    else:
        print("The budget-nine refutation was not replayed. Use --archive DIR or --regenerate.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dimacs", type=Path, help="write the independent five-state formula")
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--archive", type=Path, help="directory containing the proof branch")
    flags.add_argument("--regenerate", action="store_true", help="solve and verify a fresh proof")
    args = parser.parse_args()
    audit(args.dimacs, args.archive, args.regenerate)

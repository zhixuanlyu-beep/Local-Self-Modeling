"""Build and run the deterministic last-write suffix adversary search."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

from .anonymous_suffix_scale import join
from .anonymous_tree import belief_arena
from .validation import write_validation

ROOT = Path(__file__).resolve().parents[1]


def permutations(n, k):
    """Permutations of the count states in one fixed relation."""
    states = []
    for a, b in product(range(1, k), range(n-k+1)):
        sizes = (a, k-a, b, n-k-b)
        states.extend((sizes, x) for x in product(*(range(i+1) for i in sizes)))
    where = {s: j for j, s in enumerate(states)}
    for kind in range(4):
        order = [i ^ (kind >> 1) for i in range(4)]
        yield [where[tuple(s[i] for i in order),
                     tuple(s[i]-x[i] if kind & 1 else x[i] for i in order)]
               for s, x in states]


def side_table(n, k, orientation=False):
    """A state is a set of possible worlds conditional on one fixed relation.

    Column 4*q+a represents a failure on question q and answer a under
    relation zero. Under relation one the prediction is toggled for g=1.
    IDs zero and one are the empty and complete sets respectively.
    """
    if not 2 <= k <= n:
        raise ValueError("need two representative labels")
    full, moves = belief_arena(n, k, orientation)
    size = full.bit_length()//2
    if orientation:
        actions = [moves[g, 1-u, u ^ b] for g, u, b in product(range(2), repeat=3)]
        perms = [list(range(size))]*2+[list(reversed(range(size)))]*2
    else:
        actions = [moves[m, g, z, b] for g, z, m, b in product(range(2), repeat=4)]
        perms = list(permutations(n, k))

    sets, ids = [0, (1 << size)-1], {0: 0, (1 << size)-1: 1}
    raw = []
    for mask in sets:
        targets = []
        for action in actions:
            dest = 0
            for shift, valid in action:
                subset = valid & mask
                dest |= subset << shift if shift >= 0 else subset >> -shift
            if dest not in ids:
                ids[dest] = len(sets)
                sets.append(dest)
            targets.append(ids[dest])
        raw.append(targets)

    # Preserve the BFS numbering above independently of the answer coding.
    indices = []
    for q, a in product(range(4), repeat=2):
        g, want, write = q & 1, 1-(a >> 1), a & 1
        if orientation:
            indices.append(4*g+2*want+(want ^ write))
        else:
            indices.append(8*g+4*want+(q & 2)+write)
    rows = []
    for mask, successors in zip(sets, raw, strict=True):
        renamed = [ids[sum(1 << i for j, i in enumerate(order) if mask & (1 << j))]
                   for order in perms]
        rows.append([successors[i] for i in indices]+renamed+[mask.bit_count()])
    return rows


def synthesize(n, k, ceiling, budget, orientation=False, follow=False):
    """Return a complete graph only when the initial strategy was refuted.

    The restricted early game need not be complete. Never return an upper
    controller based on this search. Compile the history length into each key.
    """
    if type(ceiling) is not int or not 1 <= ceiling <= 30:
        raise ValueError("this implementation uses a horizon between 1 and 30")
    if type(budget) is not int or not 1 <= budget < 2**30:
        raise ValueError("node budget out of range")
    rows = side_table(n, k, orientation)
    if len(rows) >= 65536:
        raise ValueError("too many conditional sets for the packed pair")
    data = f"{len(rows)} {budget} {int(orientation)} {int(follow)}\n"
    data += "".join(" ".join(map(str, row))+"\n" for row in rows)
    with TemporaryDirectory() as tmp:
        exe = Path(tmp)/"prover"
        run(["g++", "-std=c++17", "-O3", f"-DSUFFIX_CAP={ceiling}",
             ROOT/"scripts/synthesize_anonymous_suffix.cpp", "-o", exe], check=True)
        result = run([exe], input=data, text=True, stdout=-1, check=False)
    if result.returncode in (2, 3):
        reason = "node limit" if result.returncode == 2 else "restricted search exhausted"
        raise ValueError(f"inconclusive ({reason})")
    result.check_returncode()
    nodes = [list(map(int, line.split())) for line in result.stdout.splitlines()]
    proof = dict(n=n, k=k, orientation=orientation, ceiling=ceiling, root=len(nodes), nodes=nodes)
    join(proof, cut=min(3, ceiling))
    return proof


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    parser.add_argument("k", type=int)
    parser.add_argument("ceiling", type=int)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--orientation", action="store_true")
    parser.add_argument("--follow", action="store_true",
                        help="also restrict the final questions to the last written bit")
    parser.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    output = args.pop("output")
    write_validation(output, synthesize(**args))

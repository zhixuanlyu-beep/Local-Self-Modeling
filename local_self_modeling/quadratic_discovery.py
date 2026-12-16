"""Optional proof discovery. Only this module needs pynauty 2.8.8.1."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from subprocess import run

from pynauty import Graph, autgrp, canon_label

from .quadratic_four import (
    ARCHIVE, ONE, PAIRS, PLAN, UNITS, echelon, free_units, orthogonal, permutation,
    residual, span, verified_graph, verify,
)
from .validation import read_json, write_validation


def incidence(rows):
    words = span(rows if len(rows) <= 8 else echelon(orthogonal(rows)))
    words = sorted((v for v in words if v not in (0, ONE)), key=int.bit_count)
    adj = {j: [i for i in range(16) if v >> i & 1] for j, v in enumerate(words, 16)}
    colors = [set(range(16))]
    for weight in range(2, 16, 2):
        group = {i for i, v in enumerate(words, 16) if v.bit_count() == weight}
        if group:
            colors.append(group)
    return Graph(16 + len(words), adjacency_dict=adj, vertex_coloring=colors)


def encode(order):
    return "".join(format(x, "x") for x in order[:16])


def canonical(rows):
    code = encode(canon_label(incidence(rows)))
    return tuple(echelon(map(permutation(code), rows))), code


def catalog():
    full = echelon([sum(1 << i for i in range(16) if i & m == m)
                    for m in range(16) if m.bit_count() <= 2])
    canonical_full, mapping = canonical(full)
    ranks = {11: [canonical_full]}
    for r in range(10, 0, -1):
        found = {}
        for parent in ranks[r + 1]:
            dual = echelon(orthogonal(parent))
            # Add one nontrivial equation modulo the old dual. Even
            # equations give precisely the hyperplanes containing all ones.
            for v in span(sorted(free_units(dual))):
                if v and v.bit_count() % 2 == 0:
                    rows = echelon(orthogonal(echelon(dual + [v])))
                    key, _ = canonical(rows)
                    found[key] = None
        ranks[r] = sorted(found)
        print("Rank", r, "representatives", len(found), flush=True)
    return ranks, mapping


def classify(rows, following):
    generators = [encode(p) for p in autgrp(incidence(rows))[0]]
    actions = [permutation(p) for p in generators]
    available = {x for x in span(free_units(rows)) if x and x.bit_count() % 2 == 0}
    available.difference_update(residual(v, rows) for v in PAIRS)
    orbits = []
    for v in sorted(available):
        if v not in available:
            continue
        available.remove(v)
        pending = [v]
        while pending:
            y = pending.pop()
            for act in actions:
                z = residual(act(y), rows)
                if z in available:
                    available.remove(z)
                    pending.append(z)
        child, perm = canonical(echelon([*rows, v]))
        orbits.append([v, following[child], perm] if child in following else [v])
    return [list(rows), generators, orbits]


def discover(checker):
    ranks, full = catalog()
    layers = []
    for r in range(1, 11):
        ids = {t: i for i, t in enumerate(ranks[r + 1])}
        layers.append([classify(s, ids) for s in ranks[r]])
    layers.append([[list(ranks[11][0]), [], []]])
    raw = PLAN.read_bytes()
    values = [[[0, 0, 0] for _ in layer] for layer in layers]
    report = {"plan": read_json(raw), "sha256": sha256(raw).hexdigest(),
              "layers": layers, "full": full, "values": values}
    graph, counts = verified_graph(report)
    print("Checked orbit map", dict(counts), flush=True)
    result = run([str(checker.resolve()), "--derive"], input=graph, text=True, stdout=-1, check=True)
    for line in result.stdout.splitlines():
        h, rank, *bounds = map(int, line.split())
        for triple, v in zip(values[rank - 1], bounds, strict=True):
            triple[(0, 7, 8).index(h)] = v
    verify(report, checker)
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checker", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve() == ARCHIVE.resolve():
        parser.error("choose a fresh destination to allow comparison with the archived proof")
    write_validation(args.output, discover(args.checker))

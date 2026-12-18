"""Optional discovery search for a flag rule on three bodies. Not a proof for all sizes.

Use python-sat==1.9.dev27 and the CaDiCaL 1.9.5 backend for the discovery setup.
The archived existence and lower certificates do not require this solver.
"""
from argparse import ArgumentParser
from itertools import combinations


def options(z, relation):
    rows = []
    n = len(z)
    for s in range(1 << (n+5)):
        row = []
        for i in range(n+2):
            g, b = divmod(i, n)
            m = s >> b & 1
            address = n+2*m+g
            a = s >> address & 1
            if a == z[b] ^ (relation*g):
                continue
            d = (s >> (n+4))*8+4*g+2*m+a
            children = [s ^ ((e & 1) << b) ^ ((e >> 1 & 1) << address) ^
                        ((e >> 2) << (n+4)) for e in range(8)]
            row.append((d, children))
        rows.append(row)
    return rows


def obstructions(graph, rule, blocks):
    seen = [0]*len(graph)
    path = []

    def visit(s):
        seen[s] = 1+len(path)
        for d, targets in graph[s]:
            t = targets[rule[d]]
            if seen[t] == -1:
                continue
            path.append(7*d+rule[d])
            if not seen[t]:
                visit(t)
            else:
                cycle = tuple(sorted(set(path[seen[t]-1:])))
                blocks[cycle] = True
            path.pop()
        seen[s] = -1

    for s in range(len(graph)):
        if not seen[s]:
            visit(s)


def clauses():
    for d in range(16):
        edits = list(range(7*d+1, 7*d+8))
        yield edits
        for a, b in combinations(edits, 2):
            yield [-a, -b]


def find(oriented):
    from pysat.solvers import Solver

    graphs = [options((0, 1, value), r) for value in (1, 0) for r in (0, 1)]
    tests = 0
    with Solver(name="cadical195", bootstrap_with=list(clauses())) as solver:
        if oriented:
            for d in range(16):
                if not (d & 4):
                    edit = 1 if ((d >> 1) & 1) == (d & 1) else 2
                    solver.add_clause([7*d+edit, 7*d+edit+4])
        while solver.solve():
            rule = [0]*16
            for literal in solver.get_model():
                if literal > 0:
                    d, choice = divmod(literal-1, 7)
                    rule[d] = choice+1
            failures = {}
            for graph in graphs:
                obstructions(graph, rule, failures)
            if not failures:
                return rule, tests
            for subset in failures:
                solver.add_clause([-v for v in subset])
            tests += 1
    return None, tests


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--oriented", action="store_true", help="fix the reference cell edits")
    rule, rejected = find(parser.parse_args().oriented)
    print("Rejected", rejected, "proposals. Three-body candidate:", rule)

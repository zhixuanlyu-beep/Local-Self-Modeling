"""Scalar enumeration of all normalized first- and second-pulse histories."""

from itertools import product


def census():
    truth = [tuple((t >> i) & 1 for i in range(4)) for t in range(16)]
    dual = [t for t, bits in enumerate(truth) if bits[:2] != bits[2:] and bits[::2] != bits[1::2]]
    count = perfect = 0
    first = None
    for d, a, b, m, k, j in product((6, 9), range(4), range(4), dual, range(4), dual):
        if (a == 2) == (b == 2):
            continue
        # At reset only the receipt wire varies. D, M and J are constant
        # after pulse one, hence their pulse-two values are independent of b1.
        constants = [truth[x][0] for x in (d, m, j)]
        sockets = [i for i, v in enumerate(constants) if v]
        if not sockets or len(sockets) == 3:
            continue
        for bit in (0, 1):
            initial = [constants + [x] for x in (1 - bit, bit)]
            second = [[truth[d][s[1]], truth[m][2*s[a]+s[b]], truth[j][s[k]]] for s in initial]
            releases = [i for i in range(3) if not constants[i] and all(row[i] for row in second)]
            # H can also be a release selector only if it is zero on both
            # first replies, which was excluded by the information constraint.
            if not releases:
                continue
            count += len(sockets) * len(releases) * 4 * 8 * 4
            if second[0] == second[1]:
                continue
            for other, h, command in product(range(8), range(16), range(4)):
                if truth[h][0] != bit or truth[h][2 + int(other == 1)] == bit:
                    continue
                frozen = []
                for x, y in product(range(2), repeat=2):
                    old = initial[x]
                    reply = int(old[command] == y)
                    ports = [0, reply, 0, 0, *old]
                    frozen.append((*second[x], truth[h][2*reply+ports[other]]))
                if len(set(frozen)) != 4:
                    continue
                valid = True
                for idx, state in enumerate(frozen):
                    for query, effect in enumerate(divmod(idx, 2)):
                        ports = [0, 0, query, 0, *state]
                        middle = (truth[d][state[1]], truth[m][2*state[a]+state[b]],
                                  truth[j][2*query+state[k]], truth[h][ports[other]])
                        mux = truth[m][2*middle[a]+middle[b]]
                        if truth[d][mux] != effect:
                            valid = False
                            break
                    if not valid:
                        break
                if valid:
                    perfect += len(sockets) * len(releases)
                    cells = [[3,5,d], [4+a,4+b,m], [2,4+k,j], [1,other,h]]
                    row = dict(cells=cells, outputs=[sockets[0], command, releases[0], 0])
                    if first is None or (cells, command) < (first["cells"], first["outputs"][1]):
                        first = row
    return count, perfect, first

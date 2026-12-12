"""Scalar check of all four possible second-command functions and selector fibers."""

from itertools import product

from .active_cells_reference import scalar
from .evidence import check_replay
from .joint_emergence import protocol


def verify(report):
    count = 0
    witness = None
    bits = [tuple((i >> index) & 1 for index in range(4)) for i in range(16)]
    for d, m, j, h in product((6, 9), (6, 9), range(16), range(16)):
        if bits[j][:2] == bits[j][2:] or bits[j][::2] == bits[j][1::2] or bits[h][0] == bits[h][2]:
            continue

        def update(state, reply=0, q=0, goal=0):
            return [bits[d][goal*2+state[1]], bits[m][2*state[2]+state[3]],
                    bits[j][q*2+state[3]], bits[h][reply*2+state[1]]]

        initial = [update([0]*4, 1-x) for x in range(2)]
        possible = {}
        for commands in product(range(2), repeat=2):
            frozen = []
            for x, y in product(range(2), repeat=2):
                frozen.append(update(initial[x], int(commands[x] == y)))
            if all(update(update(update(frozen[2*x+y], q=q), q=q), goal=g)[0] == (g ^ (x, y)[q])
                   for x, y, q, g in product(range(2), repeat=4)):
                possible[commands] = frozen
        if not possible:
            continue
        for a, b, lut in product(range(9), range(9), range(16)):
            def extra(old, receipt):
                ports = [0, receipt, 0, 0] + old
                return bits[lut][2*ports[a]+ports[b]]

            old = [initial[x] + [extra([0]*5, 1-x)] for x in range(2)]
            socket_choices = [i for i in range(5) if old[0][i] and old[1][i]]
            if not socket_choices:
                continue
            for index, cmd in enumerate(zip(*old)):
                if cmd not in possible:
                    continue
                end = [possible[cmd][2*x+y] + [extra(old[x], int(cmd[x] == y))]
                       for x, y in product(range(2), repeat=2)]
                ready = [i for i in range(5) if not any(s[i] for s in old) and all(s[i] for s in end)]
                count += len(ready)*len(socket_choices)
                if ready and witness is None:
                    nodes = [[3,5,d], [6,7,m], [2,7,j], [1,5,h], [a,b,lut]]
                    selectors = [socket_choices[0], index, ready[0], 0]
                    witness = dict(cells=nodes, outputs=selectors, analysis=scalar(nodes, selectors))
    check_replay(report, dict(protocol("active-cell-five"), candidates=51840000, perfect=count,
                              first=witness), "five-cell bound")
    return 51840000

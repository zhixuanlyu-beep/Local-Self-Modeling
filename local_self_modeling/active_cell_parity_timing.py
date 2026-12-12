"""Necessary wiring constraints before a parity-free query decomposition."""

from itertools import product

from .active_cell_parity import census
from .evidence import check_replay
from .joint_emergence import protocol

STUDY = "active-cell-parity-timing"


def evidence():
    single, dual = (census(k)["solutions"] for k in (False, True))
    direct = [row for row in dual if row[0] not in (6, 9) and row[2] not in (6, 9)]
    survivors = []
    for x, f, y, g, m in direct:
        for j, k in product(range(5), repeat=2):
            # D,M constant at freeze, H unconstrained, J,K read from pulse one.
            variable = [False, False, j == 4 and (f & 3) in (1, 2), k == 4 and (g & 3) in (1, 2), True]
            if not variable[j] or not variable[k] or j == k:
                continue
            if (x in (5, 10) and j != 4) or (y in (5, 10) and k != 4):
                continue
            survivors.append([x, f, y, g, m, j, k])
    return dict(protocol(STUDY), single_free=[row for row in single if row[0] not in (6, 9)],
                dual_free=direct, survivors=survivors)


def verify(report):
    from .active_cell_parity_reference import enumerate_rows
    parity = {sum((a ^ b ^ sign) << (2*a+b) for a, b in product(range(2), repeat=2)) for sign in (0, 1)}
    single = [r for r in enumerate_rows(False)["solutions"] if r[0] not in parity]
    dual = [r for r in enumerate_rows(True)["solutions"] if not parity.intersection((r[0], r[2]))]
    survivors = []
    for x, f, y, g, m in dual:
        for u, v in product(range(5), repeat=2):
            if u == v:
                continue
            for h in (3, 12):
                # Constants are immaterial here: the requested columns are
                # nonconstant. Allow any value for the second H response.
                def frozen(node):
                    if node == 4:
                        return None
                    if node < 2 or (u, v)[node-2] != 4:
                        return 0
                    table = (f, g)[node-2]
                    return sum(((table >> ((h >> b) % 2)) % 2) << b for b in range(4))
                if frozen(u) in (None, x) and frozen(v) in (None, y):
                    survivors.append([x, f, y, g, m, u, v])
                    break
    check_replay(report, dict(protocol(STUDY), single_free=single, dual_free=dual, survivors=survivors),
                 "parity-free source combinations")
    return len(dual) * 25

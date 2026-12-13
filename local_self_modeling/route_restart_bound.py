"""Frozen restart with arbitrary surviving bindings and stationary routing."""

from hashlib import sha256
from itertools import product

from .erosion_permission_bound import source
from .permission_routing import ORDER, check_replay, obstruction, paths, protocol

STUDY = "route-restart-bound"


def direct_paths():
    moves = paths()
    for group in source("route-directed-extended")["groups"]:
        _, _, events = min((len(r["witness"]["events"]), r["seed"], r["witness"]["events"])
                           for r in group["runs"] if "witness" in r)
        moves[group["address"]] = [e[0] for e in events]
    return moves


def writes(j, audit):
    # 16 denotes an unbound slot. A nonempty competition table suppresses
    # both reading and writing. The incumbent circuit stays on either veto.
    digest = sha256()
    total = changed = 0
    for rest in product(range(17), repeat=3):
        before = rest[:j] + (16,) + rest[j:]
        for dest, window, empty in product(range(4), range(16), (False, True)):
            if j == dest:
                continue
            if audit:
                slots = {i:v for i,v in enumerate(before) if v != 16}
                erase = empty and slots.get(j) == window
                if empty:
                    slots.setdefault(dest, window)
                after = tuple(slots.get(i,16) for i in range(4))
            else:
                erase = empty and before[j] == window
                after = before
                if empty and before[dest] == 16:
                    after = before[:dest] + (window,) + before[dest+1:]
            if erase or after[j] != 16:
                raise AssertionError("missing permission activated")
            total += 1
            changed += after != before
            digest.update(bytes(after))
    return dict(cases=total, changes=changed, sha256=digest.hexdigest())


def partition(audit):
    old = source("route-transfer")["matrix"]
    matrix, resolved = [], []
    guaranteed = weighted = 0
    for mask in range(16):
        row = []
        for code in range(256):
            if audit:
                present = {k for k in range(4) if mask//2**k%2 or code//4**k%4 == k}
                gaps = [k for k in ORDER if k not in present]
            else:
                gaps = [k for k in ORDER if not mask & (1<<k) and (code>>(2*k))&3 != k]
            status = old[mask][code]
            if status == "unknown":
                check_replay(len(gaps), 1, "single missing route")
                resolved.append([mask, code, gaps[0]])
            elif status == "guarantee":
                check_replay(gaps, [], "preserve prior guarantee")
            else:
                check_replay(int(status) in gaps, True, "preserve prior failures")
            row.append(str(gaps[0]) if gaps else "guarantee")
            if not gaps:
                guaranteed += 1
                weighted += 16**mask.bit_count()
        matrix.append(row)
    check_replay(resolved, source("route-directed-extended")["reclassified"], "cross-write cases")
    check_replay([guaranteed, weighted], [5**4, 65**4], "fixed row product")
    return dict(matrix=matrix, resolved=resolved, guaranteed=guaranteed, weighted=weighted)


def supports(audit):
    counts = [0]*16
    for rows in product(range(1,16), repeat=4):
        if audit:
            missing = sum(2**k for k,r in enumerate(rows) if r//2**k%2 == 0)
            for mask in range(16):
                counts[mask] += missing | mask == mask
        else:
            optional = sum(r & (1<<k) for k,r in enumerate(rows))
            sub = optional
            while True:
                counts[15 ^ sub] += 1
                if not sub:
                    break
                sub = (sub-1) & optional
    weighted = sum(n*16**m.bit_count() for m,n in enumerate(counts))
    check_replay([sum(counts), weighted], [23**4, 248**4], "stationary row product")
    return dict(by_mask=counts, guaranteed=sum(counts), weighted=weighted)


def build(audit):
    moves = direct_paths()
    proofs = [dict(obstruction(j,moves[j],audit,veto_free=True), writes=writes(j,audit))
              for j in ORDER]
    return dict(protocol(STUDY), failures=proofs, fixed=partition(audit), stochastic=supports(audit))


def evidence():
    return build(False)


def verify(report):
    check_replay(report, build(True), "cold restart support criterion")
    return sum(map(len, report["fixed"]["matrix"]))

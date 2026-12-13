"""Lift the exact five-cell classes, retaining counterexamples to closure."""

from hashlib import sha256

from .erosion_address_trap import change, feedback, reference, scalar, score, variant
from .route_restart_bound import ORDER, check_replay, direct_paths, obstruction, protocol, source
from .validation import canonical_json

STUDY = "route-padding"


def pad(p, n):
    return p[0] + ((0,0,0),)*(n-5), p[1]


def lift(move, n):
    if move < 100:
        node, offset = divmod(move, 20)
        return node*(2*n+10) + offset + (offset//8)*(n-5)
    port, offset = divmod(move-100, 4)
    return n*(2*n+10) + port*(n-1) + offset


def alternate(p, i):
    nodes, ports = change(list(map(list,p[0])), list(p[1]), i)
    return tuple(map(tuple,nodes)), tuple(ports)


def test_set(j, n, states, moves, audit):
    measure, learn = (scalar,reference) if audit else (score,feedback)
    degree = n*(2*n+10)+4*(n-1)
    def edit(p, i):
        return alternate(p,i) if audit else variant(*p,i)

    p = (((0,0,0),)*5, (0,)*4)
    entry = []
    t = 0
    for move in moves:
        target = edit(p,move)
        if audit:
            choices = [i for i in range(degree) if edit(pad(p,n),i)==pad(target,n)]
            ordinal, = choices
        else:
            ordinal = lift(move,n)
            check_replay(edit(pad(p,n),ordinal), pad(target,n), "port-preserving edit")
        veto,t = learn(t,measure(pad(p,n)),measure(pad(target,n)))
        check_replay(veto,None,"padded entrance")
        entry.append(ordinal)
        p = target
    check_replay((p,t),states[0],"entry state")
    embedded = {(pad(p,n),t):idx for idx,(p,t) in enumerate(states)}
    digest = sha256()
    escapes = wrong = accepted = 0
    failures = {}
    for (p,t),idx in embedded.items():
        old = measure(p)
        check_replay(old,measure(states[idx][0]),"unchanged incumbent")
        row = []
        for move in range(degree):
            child = edit(p,move)
            candidate = measure(child)
            veto,after = learn(t,old,candidate)
            dest = embedded.get((child,after)) if veto is None else idx
            row.append([candidate,veto,after,dest])
            violation = None
            if veto is None:
                accepted += 1
                if dest is None:
                    escapes += 1
                    violation = "escape"
            elif veto != j:
                wrong += 1
                violation = "other_veto"
            if violation and violation not in failures:
                failures[violation] = dict(index=idx, move=move, old=old, table=t,
                    program=list(sum(p[0],())+p[1]), child=list(sum(child[0],())+child[1]),
                    candidate=candidate, veto=veto, after=after)
        digest.update(canonical_json(row))
    return dict(address=j, width=n, entry=entry, states=len(states), edits=degree*len(states),
                accepted=accepted, escapes=escapes, wrong=wrong, failures=failures,
                sha256=digest.hexdigest())


def build(audit):
    moves = direct_paths()
    rows = []
    for prior in source("route-restart-bound")["failures"]:
        j = prior["address"]
        states = []
        proof = obstruction(j,moves[j],audit,veto_free=True,states=states)
        check_replay(proof,{k:v for k,v in prior.items() if k!="writes"},"original closure")
        for n in (6,8):
            rows.append(test_set(j,n,states,moves[j],audit))
    check_replay([r["address"] for r in rows[::2]],list(ORDER),"four original classes")
    return dict(protocol(STUDY),rows=rows)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"zero padding and local counterexamples")
    return sum(r["edits"] for r in report["rows"])

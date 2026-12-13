"""Exact routing support criterion for write-once permissions."""

from collections import Counter, deque
from hashlib import sha256
from itertools import product

from .erosion_address_trap import EDITS, change, check_replay, feedback, protocol, reference, scalar, score, variant
from .erosion_permission_bound import source
from .validation import canonical_json

STUDY = "permission-routing"
ORDER = (2,1,3,0)


def classify(audit):
    counts,deterministic = Counter(),Counter()
    digest = sha256()
    for rows in product(range(1,16),repeat=4):
        if audit:
            choices = [{k for k in range(4) if r//(2**k)%2} for r in rows]
            absent = [j for j in ORDER if j not in choices[j]]
            label = absent[0] if absent else 4
            fixed = all(len(x)==1 for x in choices)
        else:
            label = next((j for j in ORDER if not rows[j]&(1<<j)),4)
            fixed = all(x.bit_count()==1 for x in rows)
        counts[label] += 1
        if fixed:
            deterministic[label] += 1
        digest.update(bytes((*rows,label)))
    def partition(counter,allowed,missing):
        values = [counter[j] for j in (*ORDER,4)]
        expected = [allowed**i*missing*(allowed+missing)**(3-i) for i in range(4)]
        check_replay(values,expected+[allowed**4],"first absent diagonal")
        return values
    return dict(order=[*ORDER,"covered"],counts=partition(counts,8,7),
                deterministic=partition(deterministic,1,3),sha256=digest.hexdigest())


def paths():
    old = source("erosion-permission-bound")
    moves = lambda events: [r[0] for r in events]
    zero = moves(old["zero"][0]["path"])
    return {2:moves(old["two"]),1:moves(old["one"]),
            3:moves(old["three"])+[13,13],0:zero[:-1]+zero[-2:]}


def obstruction(address,moves,audit,*,veto_free=False,states=None):
    measure,train = (scalar,reference) if audit else (score,feedback)

    def edit(p,i):
        if not audit:
            return variant(*p,i)
        nodes,ports = change(list(map(list,p[0])),list(p[1]),i)
        return tuple(map(tuple,nodes)),tuple(ports)

    p = (((0,0,0),)*5,(0,)*4)
    table = 0
    bound = set()
    events = []
    # Circuit-only edits keep gate, latch and W zero. Choose self-routing
    # on the two address-2 contradictions, if required by this entrance.
    for i in moves:
        check_replay(i in EDITS,True,"circuit proposal")
        q = edit(p,i)
        value = measure(q)
        j,table = train(table,measure(p),value)
        if j is None:
            p = q
        else:
            check_replay(j,2,"supported entrance route")
            if j in bound:
                table ^= 1<<j
            bound.add(j)
        events.append([i,value,j,table,sorted(bound)])
    check_replay([e[2] for e in events if e[2] is not None],
                 [2,2] if not veto_free and address in (3,0) else [],"entrance writes")
    check_replay(address in bound,False,"missing permission")

    # All later contradictions must occur at the missing address. Since
    # it cannot write itself, other slot contents may be projected away.
    pending = deque([(p,table)])
    ids = {(p,table):0}
    digest = sha256()
    accepted = blocked = 0
    masks = set()
    while pending:
        p,t = pending.popleft()
        old = measure(p)
        check_replay(old!=65535,True,"imperfect component")
        masks.add(old)
        row = []
        for i in EDITS:
            q = edit(p,i)
            value = measure(q)
            j,after = train(t,old,value)
            if j is not None:
                check_replay(j,address,"all vetoes use the missing address")
                blocked += 1
                child = (p,t)
            else:
                accepted += 1
                child = (q,after)
                if child not in ids:
                    ids[child] = len(ids)
                    pending.append(child)
            row.append([value,j,ids[child]])
        digest.update(canonical_json([p,t,row]))
    if states is not None:
        states.extend(ids)
    return dict(address=address,events=events,states=len(ids),masks=sorted(masks),
                accepted=accepted,blocked=blocked,sha256=digest.hexdigest())


def build(audit):
    examples = paths()
    return dict(protocol(STUDY),partition=classify(audit),
                failures=[obstruction(j,examples[j],audit) for j in ORDER])


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"routing supports and failure components")
    return sum(report["partition"]["counts"])

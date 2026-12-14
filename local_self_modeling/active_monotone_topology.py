"""All canonical depth-three cones in the width-18 compression lemma."""

from collections import Counter
from hashlib import sha256
from itertools import combinations, product

from .active_monotone_eighteen import Dense, base
from .evidence import check_replay
from .joint_emergence import protocol

STUDY = "active-monotone-topology"
BLANK = 255


def expansions():
    # Breadth first, then release. Use the position of a first occurrence
    # as its name. Repeated parents have their children forced.
    slots = [BLANK,1]
    names = [1]

    def visit(i):
        if i==17:
            yield bytes(slots)
            return
        if i==16:
            forced = None
        else:
            parent = slots[i//2]
            if parent==BLANK:
                forced = BLANK
            elif parent<i//2:
                forced = slots[2*parent+i%2]
            else:
                forced = None
        if forced is None:
            names.append(i)
            slots.append(i)
            yield from visit(i+1)
            slots.pop()
            names.pop()
        if i-len(names)<=3:
            options = [forced] if forced is not None else names+([BLANK] if i!=16 else [])
            for v in options:
                slots.append(v)
                yield from visit(i+1)
                slots.pop()
    yield from visit(2)


def partitions():
    # Independently specify all nonrepresentative positions and partition
    # each among earlier representatives and the external symbol.
    for missing in range(4):
        for indices in combinations(range(2,17),missing):
            choices = [[j for j in range(1,i) if j not in indices]+([BLANK] if i<16 else [])
                       for i in indices]
            for replacements in product(*choices):
                p = [BLANK,*range(1,17)]
                for i,v in zip(indices,replacements):
                    p[i] = v
                outgoing = {BLANK:(BLANK,BLANK)}
                for i in range(1,8):
                    pair = (p[2*i],p[2*i+1])
                    if outgoing.setdefault(p[i],pair)!=pair:
                        break
                else:
                    yield bytes(p)


def size(slots):
    return len(set(slots)-{None})


def choose(slots,audit):
    if audit:
        large = size(slots)>13
        eligible = []
        for i in range(4,8):
            parent = slots[i//2]
            if parent is None or slots[1:8].count(parent)!=1 or (large and parent==slots[0]):
                continue
            group = (slots[i],slots[2*i],slots[2*i+1])
            single = sum(slots.count(v)==1 for v in group)
            if None not in group and single>=2:
                eligible.append((-single,i))
        return min(eligible)[1] if eligible else None
    cells = [[0,0,0] for _ in range(26)]
    for i in range(1,8):
        if slots[i] is not None:
            cells[slots[i]][:2] = [0 if v is None else 4+v for v in slots[2*i:2*i+2]]
    p = cells,[0,0,slots[0],slots[1]]
    check_replay(base.expansion(*p),slots,"actual expanded cone")
    try:
        parent,side,_ = Dense.choose(p)
    except ValueError:
        return None
    return 2*slots[1:4].index(parent)+2+side


def build(audit):
    digest = sha256()
    counts = Counter()
    failures = []
    for record in sorted(partitions() if audit else expansions()):
        slots = [None if v==BLANK else v for v in [record[16],*record[1:16]]]
        start = size(slots)
        counts[f"size_{start}"] += 1
        if set(slots[1:8]) & set(slots[8:]) - {None}:
            counts["cross_depth"] += 1
        digest.update(record)
        steps = []
        while size(slots)>12:
            c = size(slots)
            i = choose(slots,audit)
            if i is None or len(steps)>=4:
                failures.append([list(record),steps,"no progress"])
                break
            steps.append(i)
            parent = slots[i//2]
            if parent==slots[0]:
                counts["release_steps"] += 1
            before = slots.count(None)
            group = [slots[i],slots[i*2],slots[i*2+1]]
            if (None in group or sum(slots.count(v)==1 for v in group)<2 or
                    slots[1:8].count(parent)!=1 or (c>=14 and parent==slots[0])):
                failures.append([list(record),steps,"unsafe parent or group"])
                break
            slots[i] = 15+2*len(steps)
            slots[2*i:2*i+2] = [slots[i]+1,None]
            if size(slots)>c or slots.count(None)!=before+1:
                failures.append([list(record),steps,"incorrect size"])
                break
            counts["ties"] += int(size(slots)==c)
        counts[f"steps_{len(steps)}"] += 1
        digest.update(bytes([*steps,0]))
    return dict(protocol(STUDY),counts=dict(counts),failures=failures,sha256=digest.hexdigest())


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"all action cones modulo renaming")
    return sum(v for k,v in report["counts"].items() if k.startswith("size_"))

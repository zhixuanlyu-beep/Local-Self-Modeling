"""Compress a depth-two branch without touching published behavior."""

from collections import Counter
from random import Random

from . import active_monotone_sharing as sharing
from .active_cell_hold_reference import trial
from .active_cell_reuse import layout
from .active_cell_width import encode
from .active_cells import variant
from .active_cells_reference import change
from .evidence import EvidenceError, check_replay
from .joint_emergence import protocol
from .undifferentiated_cells import FULL

STUDY = "active-monotone-fold"


PAIRS = "active-monotone-pairs"


def cases(audit,n=21):
    for seed in range(256):
        rng = Random(seed)
        draw = (lambda n: rng.choice(range(n))) if audit else rng.randrange
        yield "random",seed,[[draw(n+4),draw(n+4),draw(16)] for _ in range(n)], [draw(n) for _ in range(4)]
    for kind,seed,nodes,wires in sharing.cases(audit):
        if kind!="random":
            yield kind,seed,nodes[:n],wires
        if kind=="tree" and seed<128:
            mixed = nodes[:n]
            mixed[15] = [1,0,4 if seed%2 else 1]
            yield "mixed",seed,mixed,wires


        if n in (19,20) and kind=="tree" and seed<64:
            for j,other in enumerate((4,5,6)):
                x,y = sorted({4,5,6}-{other})
                for cross in (False,True):
                    altered = [list(node) for node in nodes[:n]]
                    for a,b in ((3,other),(x,y)):
                        altered[b][0] = 4+a if cross else nodes[a][0]
                    yield "cross" if cross else "paired",3*seed+j,altered,wires


def expansion(cells,ports):
    # Slots in the binary expansion, including repeated nodes.
    slots = [ports[2],ports[3]]
    for i in range(1,8):
        slots.extend([None,None] if slots[i] is None else
                     [x-4 if x>=4 else None for x in cells[slots[i]][:2]])
    return slots


def branch(cells,ports,guard=True):
    slots = expansion(cells,ports)
    count = Counter(slots)
    for i in range(4,8):
        group = [slots[i],slots[2*i],slots[2*i+1]]
        if (not guard or slots[i//2]!=ports[2]) and all(v is not None and count[v]==1 for v in group):
            return slots[i//2],i%2,group
    if len(cells)==20:
        for i in range(4,8):
            group = [slots[i],slots[2*i],slots[2*i+1]]
            if (not guard or slots[i//2]!=ports[2]) and None not in group and count[group[0]]==1 and sorted(count[v] for v in group)==[1,1,2]:
                return slots[i//2],i%2,group
    raise EvidenceError("no compressible branch")


def fold(p,guard=True,compression=None):
    cells,ports = p
    fs,core,inside,outside,free = layout(cells,ports)
    parent,k,(root,left,right) = branch(cells,ports,guard) if compression is None else compression.choose(p)
    reps = inside | outside
    for i in sorted(core):
        for j,v in enumerate(cells[i][:2]):
            if v>=4 and v-4 not in core:
                yield i,j,4+reps[fs[v-4]]
    for j in (0,1):
        if ports[j] not in core:
            yield len(cells),j,reps[fs[ports[j]]]

    early = fs[ports[2]]
    first = 3-early if early else 2
    if len(cells)==18 and not early and len(core)==16 and 2 not in reps and 1 in reps:
        first = 1
    if first not in reps:
        reps[first] = free.pop()
        yield from sharing.write(reps[first],1,0,(first&1)+2*(first&2))
    src = reps[first]

    def second(i,s,r):
        x,y,table = cells[i]
        def value(v):
            if v>=4:
                return (fs[v-4]>>s)&1
            return r if v==1 else 0
        return (table>>(2*value(x)+value(y)))&1

    bits = 0
    for s in (0,1):
        for r in (0,1):
            def read(i):
                return (fs[i]>>s)&1 if (early>>s)&1 else second(i,s,r)
            value = (cells[root][2]>>(2*read(left)+read(right)))&1
            bits |= value<<(2*((first>>s)&1)+r)
    if compression is not None:
        delay = yield from compression.install(p,free,reps,src,bits,root)
        yield parent,k,4+delay
        return
    summary = free.pop()
    if free:
        delay = free.pop()
        yield from sharing.write(summary,4+src,1,bits)
        yield from sharing.write(delay,4+summary,0,12)
    else:
        # Saturate the old table before changing either input. Address
        # zero remains one throughout the subsequent change to NOT.
        delay = outside[3]
        yield from sharing.write(summary,4+src,1,bits^15)
        yield delay,2,15
        yield from sharing.write(delay,4+summary,0,3)
    yield parent,k,4+delay


def size(p):
    return len(layout(*p)[1])


def witness(case,drift,compression=None):
    kind,seed,cells,ports = case
    p = tuple(map(tuple,cells)),tuple(ports)
    limit = {18:640,19:512,20:384,21:320}[len(cells)]
    moves = []
    masks = [sharing.old.measure(p,drift)]
    sizes = [size(p)]
    ends = []

    def run(steps):
        nonlocal p
        for item in steps:
            for move in encode(p,item):
                p = variant(*p,move)
                moves.append(move)
                masks.append(sharing.old.measure(p,drift))
                if masks[-1]==FULL or masks[-2]&~masks[-1] or len(moves)>=limit:
                    return

    if len(cells)==18 and sizes[0]==16 and masks[0]!=FULL:
        run(compression.prepare(p))
        if moves:
            ends.append(len(moves))
            sizes.append(size(p))
    while sizes[-1]>max(12,len(cells)-7) and masks[-1]!=FULL:
        if compression is not None:
            empty = expansion(*p).count(None)
            if len(cells)==19 and sizes[-1]==13 and not empty:
                break
        run(fold(p,compression=compression))
        ends.append(len(moves))
        sizes.append(size(p))
        if compression is not None:
            if expansion(*p).count(None)!=empty+1 or sizes[-1]>sizes[-2]:
                raise EvidenceError("failed to free a slot")
        elif sizes[-1]>=sizes[-2] and not (len(cells)==20 and sizes[-2:]==[14,14] and sizes.count(14)==2):
            raise EvidenceError("failed cone compression")
    if masks[-1]!=FULL:
        if len(cells)==18 and size(p)==12:
            run(compression.finish(p,drift))
        else:
            run(sharing.construct(p,drift,folded=True))
    return dict(kind=kind,seed=seed,drift=drift,sizes=sizes,ends=ends,
                edits=moves,masks=masks,success=masks[-1]==FULL)


def evidence(study=STUDY):
    n = 21 if study==STUDY else 20
    data = protocol(study)
    if n==20:
        data["clarification"] = protocol(PAIRS+"-clarification")
    return dict(data,paths=[witness(c,d) for c in cases(False,n) for d in (0,1)])


def replay(case,row,d):
    kind,seed,cells,ports = case
    n = len(cells)
    def count():
        seen = {ports[2]}
        def walk(v,depth):
            seen.add(v)
            if depth:
                for x in cells[v][:2]:
                    if x>=4:
                        walk(x-4,depth-1)
        x,y,t = cells[ports[2]]
        early = t&1 and (t>>(2*(x==1)+(y==1)))&1
        walk(ports[3],2 if early else 3)
        return len(seen)

    sizes = [count()]
    masks = []
    cutoff = max(row["ends"],default=0)
    for index,move in enumerate([None]+row["edits"]):
        if index:
            if type(move)!=int or move not in range(2*n*n+14*n-4) or masks[-1]==FULL:
                raise EvidenceError("illegal edit")
            cells,ports = change(cells,ports,move)
        if index in row["ends"]:
            sizes.append(count())
            if sizes[-1]>sizes[-2] or (sizes[-1]==sizes[-2] and n not in (18,19) and
                    not (n==20 and sizes[-2:]==[14,14] and sizes.count(14)==2)):
                raise EvidenceError("unchanged core")
        values = [trial(cells,ports,t,d) for t in range(16)]
        if index<=cutoff:
            behavior = [(x["probes"],x["commands"]) for _,x in values]
            if index:
                check_replay(behavior,original,"probe history and published commands")
            else:
                original = behavior
        masks.append(sum(ok<<t for t,(ok,_) in enumerate(values)))
        if index and masks[-2]&~masks[-1]:
            raise EvidenceError("lost success")
    if masks[-1]!=FULL or len(masks)>{18:641,19:513,20:385,21:321}[n]:
        raise EvidenceError("incomplete formation")
    check_replay(row,dict(kind=kind,seed=seed,drift=d,sizes=sizes,ends=row["ends"],
                          edits=row["edits"],masks=masks,success=True),"folded path")


def verify(report,study=STUDY):
    check_replay(report,evidence(study),"deterministic path construction")
    for c,i in zip(cases(True,21 if study==STUDY else 20),range(0,len(report["paths"]),2),strict=True):
        for d in (0,1):
            replay(c,report["paths"][i+d],d)
    return len(report["paths"])

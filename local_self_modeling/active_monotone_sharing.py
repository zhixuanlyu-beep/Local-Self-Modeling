"""Share first-tick functions while installing a success-preserving decoder."""

from random import Random

from . import active_monotone as old
from .active_cell_reuse import layout, signature
from .active_cell_width import encode
from .active_cells import variant
from .evidence import EvidenceError, check_replay
from .joint_emergence import protocol
from .undifferentiated_cells import FULL

STUDY = "active-monotone-sharing"


def cases(audit):
    for seed in range(256):
        rng = Random(seed)
        draw = (lambda n: rng.choice(range(n))) if audit else rng.randrange
        nodes = [[draw(26),draw(26),draw(16)] for _ in range(22)]
        yield "random",seed,nodes,[draw(22) for _ in range(4)]
    for kind,seed,nodes,wires in old.cases(audit):
        if kind == "random":
            continue
        yield kind,seed,nodes[:22],wires
        if kind == "tree":
            modified = [list(row) for row in nodes[:22]]
            modified[3][0] = 2
            yield "query",seed,modified,wires


def write(i,x,y,table):
    yield i,0,x
    yield i,1,y
    yield i,2,table


def decoder(n, bank, values, final, short=False, repair=True, flip=None):
    a,u,left,right = bank[:4]
    def table(q):
        return sum(values[x,r,q] << (2*x+r) for x in range(2) for r in range(2))
    yield from write(u,4+a,1,table(0) ^ (15 if flip==0 else 0))
    if short:
        check_replay(table(0),table(1),"maximal tree cannot read query")
        yield from write(left,4+u,0,12)
        yield from write(right,4+left,0,3 if repair else 12)
        if repair:
            final = (final>>2) | ((final&3)<<2)
        both,out = right,bank[4]
    else:
        v,both,out = bank[4:]
        yield from write(v,4+a,1,table(1) ^ (15 if flip==1 else 0))
        yield from write(left,4+u,2,14 if flip==0 else 4)
        yield from write(right,4+v,2,13 if flip==1 else 7)
        yield from write(both,4+left,4+right,7 if flip==0 else 13)
    yield from write(out,4+both,3,final)
    yield n,3,out


def construct(p, drift, version=3, *, folded=False, direct_only=False):
    repair = version>=2
    cells,ports = p
    n = len(cells)
    if n < 22 and not (folded and n in (18,19,20,21)):
        raise ValueError("width at least 22 required")
    fs,core,inside,outside,free = layout(cells,ports)
    socket,command,early = (fs[i] for i in ports[:3])
    labels,final = old.profiles(p)
    first = 0 if early==3 else 2 if not early else 3-early
    short = len(core)==16 or (n==19 and len(core)==13)
    reps = inside | outside

    if early==3:
        command = 0
    delayed,perfect = {},{}
    for s in range(2):
        for r in range(2):
            b = (command>>s & 1) ^ (1-r)
            observed = not (early>>s & 1) and (socket>>s & 1)
            for q in range(2):
                delayed[s,r,q] = labels.get(4*(1-s)+2*(b if observed else 0)+q,0)
                perfect[s,r,q] = (1-s,b)[q] ^ drift
    flex = direct_only or (version==3 and len(core)==(n-7 if folded else 15) and early==0)
    dependent = [(s,q) for s in range(2) for q in range(2)
                 if delayed[s,0,q]!=delayed[s,1,q]]
    if flex and dependent:
        first = 2 if dependent[0][0]==0 else 1
    if early==3:
        values = {(x,r,q):delayed[r,0,q] for x,r,q in delayed}
    else:
        values = {(first>>s & 1,r,q):v for (s,r,q),v in delayed.items()}

    def redirect():
        for i in sorted(core):
            for k,v in enumerate(cells[i][:2]):
                if v>=4 and v-4 not in core:
                    yield i,k,4+reps[fs[v-4]]
        for k in (0,1):
            if ports[k] not in core:
                yield n,k,reps[fs[ports[k]]]

    yield from redirect()
    if first not in reps:
        a = free.pop()
        yield from write(a,1,0,(first&1)+2*(first&2))
    else:
        a = reps[first]

    # Stage the two query gates before their data inputs exist. Each can
    # replace a constant leaf, including for the two probe selectors.
    left,right = free.pop(),free.pop()
    if not short or repair:
        yield from write(left,0,0 if short else 2,12 if short else 4)
        yield from write(right,0,0 if short else 2,3 if short else 7)
        for f,i in ((0,left),(3,right)):
            if f in outside and outside[f]!=a:
                reps[f] = i
                free.append(outside[f])
        yield from redirect()
    flip = None
    direct = flex and not dependent
    if direct or short:
        bank = [a,free.pop(),left,right,free.pop()]
    else:
        u,v = free.pop(),free.pop()
        if flex and 3-first in outside:
            q = dependent[0][1]
            bits = sum(values[x,r,q] << (2*x+r) for x in range(2) for r in range(2))
            if (bits & 3) != 3-first:
                bits ^= 15
                flip = q
            reps[3-first] = (u,v)[q]
            yield from write(reps[3-first],4+a,1,bits)
            yield from redirect()
            free.append(outside[3-first])
        bank = [a,u,left,right,v,free.pop(),free.pop()]
    socket_node,cmd = [i if i in core else reps[fs[i]] for i in ports[:2]]
    if early==3:
        yield n,0,a
        yield n,1,a
        socket_node = cmd = a

    if direct:
        _,copy,_,_,out = bank
        bits = sum(values[x,0,q] << (2*x+q) for x in range(2) for q in range(2))
        yield from write(copy,4+a,0,12)
        yield from write(left,4+copy,2,bits ^ (15 if bits&1 else 0))
        yield from write(right,4+left,0,3)
        yield from write(out,4+right,3,final if bits&1 else (final>>2)|((final&3)<<2))
        yield n,3,out
    else:
        yield from decoder(n,bank,values,final,short,repair,flip)

    def spare(live,count):
        return [i for i in range(n) if i not in live][:count]

    keep = set(bank) | {socket_node,cmd,ports[2]}
    for v in cells[ports[2]][:2]:
        if v>=4:
            keep.add(v-4 if v-4 in core else reps[fs[v-4]])
    clock,release = spare(keep,2)
    yield from write(clock,0,0,1)
    yield from write(release,4+clock,0,12)
    yield n,2,release
    if early==3:
        second = spare(set(bank)|{clock,release},7)
        yield from write(second[0],1,0,4)
        yield from decoder(n,second,delayed,final)
        bank = second
    yield n,0,clock
    last = spare(set(bank)|{cmd,clock,release},7)
    yield from write(last[0],1,0,4)
    yield from decoder(n,last,perfect,6)


def witness(case,drift,version=3):
    kind,seed,nodes,wires = case
    p = tuple(map(tuple,nodes)),tuple(wires)
    masks,edits = [old.measure(p,drift)],[]
    failed = False
    steps = construct(p,drift,version)
    while masks[-1]!=FULL and len(edits)<256:
        try:
            item = next(steps)
        except StopIteration:
            break
        except IndexError as exc:
            if version==3 or str(exc)!="pop from empty list":
                raise
            failed = True
            break
        for move in encode(p,item):
            p = variant(*p,move)
            edits.append(move)
            masks.append(old.measure(p,drift))
            if masks[-1]==FULL or len(edits)>=256 or masks[-2] & ~masks[-1]:
                break
        if len(masks)>1 and masks[-2] & ~masks[-1]:
            break
    return dict(kind=kind,seed=seed,early=signature(nodes[wires[2]]),
                edits=edits,masks=masks,success=masks[-1]==FULL,exhausted=failed)


def version(study):
    return (STUDY,STUDY+"-repair",STUDY+"-flex").index(study)+1


def evidence(study):
    return dict(protocol(study),paths=[witness(c,d,version(study)) for c in cases(False) for d in (0,1)])


def verify(report, study):
    check_replay(report,evidence(study),"construction")
    count = 0
    for c in cases(True):
        for d in (0,1):
            row = report["paths"][count].copy()
            exhausted = row.pop("exhausted")
            old.replay(c,row,d)
            if exhausted:
                _,core,inside,outside,_ = layout(*c[2:])
                early = row["early"]
                needed = 2 if early==0 else 3-early
                reserve = set(outside)|({needed}-set(inside))
                if len(core)!=16 or version(study)>1:
                    reserve -= {0,3}
                cost = len(core)+len(reserve)+(4 if len(core)==16 else 6)
                if version(study)==3 or cost<=22:
                    raise EvidenceError("unexplained allocation failure")
            elif not row["success"] or len(row["edits"])>256:
                raise EvidenceError("failed width-22 construction")
            count += 1
    return count

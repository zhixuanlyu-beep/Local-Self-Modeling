"""Reuse occupied first-response cells when a width-19 tree leaves no workspace."""

from collections import Counter
from itertools import product

from . import active_monotone_alias as alias
from . import active_monotone_fold as base
from .active_cell_reuse import signature, layout
from .active_cells_reference import change
from .evidence import EvidenceError, check_replay
from .joint_emergence import protocol

STUDY = "active-monotone-inplace"


def cases(audit):
    for kind,seed,cells,ports in base.cases(audit,19):
        yield kind,seed,cells,ports
        if kind=="query" and seed<64:
            modified = [list(c) for c in cells]
            modified[6][:2] = [8,9]
            yield "roots",seed,modified,ports
    for study in (alias.ALIAS,alias.SIGN):
        for kind,seed,cells,ports in alias.cases(study,audit):
            if kind.startswith("20-"):
                yield study[-4:]+kind[2:],seed,cells[:19],ports


def canonical(i,node):
    f = signature(node)
    if node[1]!=1:
        yield i,2,(f&1)*3+(f>>1)*12
        yield i,1,1
    yield i,2,5*f
    yield i,0,0


def occupied(bits):
    # In a full cone with no vacant cell, outside signatures are 1-s, s, 1.
    if bits&3 in (1,2):
        return 3-(bits&3),3,bits^15
    flip = not bits&1
    return 3,1 if flip else 2,bits^(15 if flip else 0)


class Compression:
    @staticmethod
    def choose(p):
        slots = base.expansion(*p)
        count = Counter(slots)
        c = base.size(p)
        options = []
        for i in range(4,8):
            group = slots[i],slots[2*i],slots[2*i+1]
            if None in group or (c>=15 and slots[i//2]==slots[0]):
                continue
            repeated = sum(count[x]>1 for x in group)
            if repeated<=1:
                options.append((repeated,i,group))
        if not options:
            raise EvidenceError("no eligible depth-two group")
        _,i,group = min(options)
        return slots[i//2],i%2,group

    @staticmethod
    def install(p,free,reps,src,bits,root):
        cells,ports = p
        fs,core,_,_,vacant = layout(cells,ports)
        # fold() has already installed a missing first-signal representative.
        if src in vacant:
            f = next(k for k,v in reps.items() if v==src)
            cells = list(cells)
            cells[src] = (1,0,(f&1)+2*(f&2))
            fs[src] = f
        if len(free)>=2:
            u,v = free[-2:]
            invert = fs[root]&1
            yield from base.sharing.write(u,4+src,1,bits^(15 if invert else 0))
            yield from base.sharing.write(v,4+u,0,3 if invert else 12)
            return v

        if free:
            u = free[0]
            f,v = next((f,i) for f,i in reps.items() if i not in core)
            table = bits^(15 if f&1 else 0)
        else:
            a,f,table = occupied(bits)
            u,v = reps[a],reps[f]
            if u in core or v in core or fs[src]!=2:
                raise EvidenceError("not a saturated constant-zero tree")
            yield from canonical(u,cells[u])
        yield from base.sharing.write(u,4+src,1,table)
        # An allocated source may itself become the delay. Only its first
        # response is read by the summary node.
        check_replay(fs[v],f,"delay input signature")
        yield from canonical(v,cells[v])
        yield from base.sharing.write(v,4+u,1,f+4*(1-(f&1)))
        return v


def local_checks(audit):
    allocations = []
    for bits in range(16):
        u,v,table = occupied(bits)
        check_replay(u!=v and u==table%4,True,"first responses")
        for s,r in product(range(2),repeat=2):
            value = (table>>(2*s+r))&1
            check_replay(value^(v&1),(bits>>(2*s+r))&1,"decoded query")
        allocations.append([u,v,table])
    counts = Counter()
    for node in product(range(23),range(23),range(16)):
        p = [[list(node)]+[[0,0,0]]*18,[0]*4]
        f = signature(node)
        for item in canonical(0,node):
            for move in base.encode(p,item):
                p = (change if audit else base.variant)(*p,move)
                x,y,t = p[0][0]
                sig = (t%2)+2*((t//2**(2*(x==1)+(y==1)))%2)
                if sig!=f:
                    raise EvidenceError("changed first response")
        check_replay(list(p[0][0]),[0,1,5*f],"canonical form")
        counts[str(f)] += 1
    return dict(allocations=allocations,signatures=dict(counts))


def evidence():
    return dict(protocol(STUDY),checks=local_checks(False),
                paths=[base.witness(c,d,Compression) for c in cases(False) for d in (0,1)])


def verify(report):
    check_replay(report,evidence(),"in-place construction")
    check_replay(report["checks"],local_checks(True),"canonical conversion")
    for c,i in zip(cases(True),range(0,len(report["paths"]),2),strict=True):
        for d in (0,1):
            base.replay(c,report["paths"][i+d],d)
    return len(report["paths"])

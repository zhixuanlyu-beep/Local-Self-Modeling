"""Six-cell switching and first-response substitution under full protection."""

from collections import Counter
from functools import lru_cache
from itertools import product

from . import active_cell_second_tick, active_cell_second_tick_reference
from . import active_monotone_decoder as codes
from . import active_monotone_fold as base
from .active_cell_reuse import layout
from .active_monotone_inplace import Compression, canonical
from .active_monotone_sharing import decoder, old, write
from .evidence import EvidenceError, check_replay
from .joint_emergence import protocol

STUDY = "active-monotone-eighteen"


def cases(audit):
    src = active_cell_second_tick_reference if audit else active_cell_second_tick
    for kind,seed,nodes,wires in src.sources():
        nodes = nodes+[[0,0,0] for _ in range(18-len(nodes))]
        yield kind,seed,nodes,wires
        if kind!="tree" or seed>=128:
            continue
        mixed = nodes[:]
        mixed[15] = [1,0,4 if seed%2 else 1]
        yield "mixed",seed,mixed,wires
        if seed>=64:
            continue
        for case in ("query","paired","cross","roots","alias"):
            cells = [list(node) for node in nodes]
            ports = list(wires)
            if case in ("query","roots"):
                cells[3][0] = 2
            if case=="roots":
                cells[6][:2] = [8,9]
            if case in ("paired","cross"):
                for a,b in ((3,4),(5,6)):
                    cells[b][0] = 4+a if case=="cross" else cells[a][0]
            if case=="alias":
                ports[2] = 1
                cells[1][2],cells[3][2] = 6,9
            yield case,seed,cells,ports
    for kind,seed,cells,ports in base.sharing.cases(audit):
        if kind=="trap":
            yield kind,seed,cells[:18],ports


@lru_cache(None)
def catalog(early):
    return codes.catalogs(early,False)[0]


def six(key,early):
    bank = catalog(early)
    return codes.circuit(bank.get((key,True),bank.get((key,False))))


class Dense(Compression):
    @staticmethod
    def choose(p):
        slots = base.expansion(*p)
        count = Counter(slots)
        c = base.size(p)
        options = []
        for i in range(4,8):
            parent = slots[i//2]
            if slots[1:8].count(parent)>1 or (c>=14 and parent==slots[0]):
                continue
            group = slots[i],slots[2*i],slots[2*i+1]
            if None not in group:
                repeats = sum(count[x]>1 for x in group)
                if repeats<=1:
                    options.append((repeats,i,group))
        if not options:
            raise EvidenceError("no safe compression")
        _,i,group = min(options)
        return slots[i//2],i%2,group

    @staticmethod
    def prepare(p):
        cells,ports = p
        fs,core,inner,outside,free = layout(*p)
        reps = inner | outside
        early = fs[ports[2]]
        missing = (3-early not in reps) if early else not ({1,2}&set(reps))
        if len(free)>int(missing):
            return
        slots = base.expansion(*p)
        rows = {}
        for v in slots[8:]:
            x,y,t = cells[v]
            def val(s,r):
                def bit(z):
                    return fs[z-4]>>s&1 if z>=4 else r*int(z==1)
                return t>>(2*bit(x)+bit(y))&1
            rows[v] = [sum(val(s,r)<<r for r in (0,1)) for s in (0,1)]
        def visible(v):
            return tuple(fs[v]>>s&1 if early>>s&1 else rows[v][s] for s in (0,1))
        for i in range(8,16):
            v = slots[i]
            if sum(fs[w]==fs[v] for w in core)==1:
                continue
            for w in rows:
                if v!=w and visible(v)==visible(w):
                    yield slots[i//2],i%2,4+w
                    return
        for i in range(8,16):
            v = slots[i]
            if sum(fs[w]==fs[v] for w in core)==1:
                continue
            for f,w in outside.items():
                for g,src in reps.items():
                    for row in range(4):
                        if all(((f^fs[v])>>s&1)==0 if early>>s&1 else
                               (row if g>>s&1 else f)==rows[v][s] for s in (0,1)):
                            yield from canonical(w,cells[w])
                            yield from write(w,4+src,1,f+4*row)
                            yield slots[i//2],i%2,4+w
                            return
        raise EvidenceError("no second-response substitute")

    @staticmethod
    def finish(p,drift):
        cells,ports = p
        fs,core,inner,outside,free = layout(*p)
        socket,command,early = (fs[v] for v in ports[:3])
        labels,h = old.profiles(p)
        delayed,perfect = {},{}
        for s,r,q in product(range(2),repeat=3):
            b = (command>>s&1) ^ (1-r)
            observed = (socket>>s&1) and not (early>>s&1)
            delayed[s,r,q] = labels.get(4*(1-s)+2*(b if observed else 0)+q,0)
            perfect[s,r,q] = (1-s,b)[q]^drift
        key = tuple(delayed.values())
        nodes = six(key,{0:None,1:0,2:1}[early])
        if nodes is None:
            # Only s and q matter. Use the direct decoder and keep the
            # opposite first signal in a spare cell.
            yield from base.sharing.construct(p,drift,folded=True,direct_only=True)
            return
        nodes[-1][-1] = h
        reps = inner | outside
        for i in sorted(core):
            for k,x in enumerate(cells[i][:2]):
                if x>=4 and x-4 not in core:
                    yield i,k,4+reps[fs[x-4]]
        for k in (0,1):
            if ports[k] not in core:
                yield 18,k,reps[fs[ports[k]]]
        # Reserve each old representative for a matching first response.
        bank = [None]*6
        for f,v in outside.items():
            i = next(i for i,node in enumerate(nodes[:4])
                     if bank[i] is None and base.sharing.signature(node)==f)
            bank[i] = v
        bank = [free.pop() if i is None else i for i in bank]
        for v,(x,y,t) in zip(bank,nodes):
            if v in outside.values():
                if y==1:
                    yield from canonical(v,cells[v])
                else:
                    yield v,2,15 if fs[v]==3 else 0
            yield from write(v,4+bank[x-4],4+bank[y-4] if y>=4 else y,t)
        yield 18,3,bank[-1]
        def actual(v):
            return v if v in core else reps[fs[v]]
        cmd = actual(ports[1])
        control = {actual(ports[0]),cmd,ports[2]}
        control.update(actual(x-4) for x in cells[ports[2]][:2] if x>=4)
        def spare(used,n):
            return [i for i in range(18) if i not in used][:n]
        if early:
            bridge = spare(control|set(bank),7)
            first = 3-early
            values = {(first>>s&1,r,q):v for (s,r,q),v in delayed.items()}
            yield from write(bridge[0],1,0,(first&1)+2*(first&2))
            yield from decoder(18,bridge,values,h)
            bank = bridge
        clock,release = spare(control|set(bank),2)
        yield from write(clock,0,0,1)
        yield from write(release,4+clock,0,12)
        yield 18,2,release
        yield 18,0,clock
        last = spare(set(bank)|{clock,release,cmd},7)
        yield from write(last[0],1,0,4)
        yield from decoder(18,last,perfect,6)


def evidence():
    return dict(protocol(STUDY),codes=codes.evidence()["rows"],
                paths=[base.witness(c,d,Dense) for c in cases(False) for d in (0,1)])


def verify(report):
    check_replay(report,evidence(),"width 18 construction")
    check_replay(report["codes"],codes.build(True)["rows"],"six-node labels")
    for c,i in zip(cases(True),range(0,len(report["paths"]),2),strict=True):
        for d in (0,1):
            base.replay(c,report["paths"][i+d],d)
    return len(report["paths"])

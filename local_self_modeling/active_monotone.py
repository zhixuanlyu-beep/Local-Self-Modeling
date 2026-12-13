"""Offline success-preserving circuit synthesis at fixed width."""

from random import Random

from . import active_cell_reuse, active_cell_reuse_reference
from .active_cell_hold_reference import trial
from .active_cell_width import encode, sharing
from .active_cells import acquire, deploy, variant
from .active_cells_reference import change
from .evidence import EvidenceError, check_replay
from .joint_emergence import protocol
from .route_restart_bound import direct_paths
from .undifferentiated_cells import EFFECT, FULL, GOAL

STUDY = "active-monotone"


def cases(audit):
    for seed in range(256):
        rng = Random(seed)
        nodes = [[rng.randrange(32),rng.randrange(32),rng.randrange(16)] for _ in range(28)]
        yield "random",seed,nodes,[rng.randrange(28) for _ in range(4)]
    source = active_cell_reuse_reference if audit else active_cell_reuse
    for kind,seed,nodes,wires in source.sources():
        if kind != "random":
            yield kind,seed,nodes+[[0,0,0]]*(28-len(nodes)),wires
    for j,moves in direct_paths().items():
        nodes,wires = [[0,0,0]]*5,[0]*4
        for m in moves:
            nodes,wires = change(nodes,wires,m)
        yield "trap",j,nodes+[[0,0,0]]*23,wires


def measure(p, drift):
    ready,frozen,_ = acquire(*p)
    return ready & (deploy(p[0],p[1][3],frozen) ^ (FULL if drift else 0))


def profiles(p):
    ready,frozen,_ = acquire(*p)
    commands = deploy(p[0],p[1][3],frozen) ^ FULL ^ EFFECT ^ GOAL
    pairs = {k:(commands>>(2*k))&3 for k in range(8) if ready & (1<<(2*k))}
    kinds = sorted(set(pairs.values())) or [0]
    if len(kinds)>2:
        raise EvidenceError("late goal depends on more than one internal input")
    return {k:kinds.index(v) for k,v in pairs.items()},sum(v<<(2*i) for i,v in enumerate(kinds))


def construct(p, drift, repair):
    cells,ports = p
    n = len(cells)
    core,free,rep,_ = sharing(cells,ports)
    if len(free)<9 or n<28:
        raise ValueError("construction requires width at least 28")
    for i in sorted(core):
        for k,x in enumerate(cells[i][:2]):
            if x>=4 and x-4 in free:
                yield i,k,4+rep[x-4]
    for k in (0,1):
        if ports[k] in free:
            yield n,k,rep[ports[k]]

    def write(i,x,y,table):
        for k,v in enumerate((x,y,table)):
            yield i,k,v

    def decoder(indices, first, values, final):
        a,u,v,left,right,both,out = indices
        yield from write(a,1,0,(first&1)+2*(first&2))
        for q,i in enumerate((u,v)):
            yield from write(i,4+a,1,sum(values[x,r,q]<<(2*x+r)
                                        for x in range(2) for r in range(2)))
        yield from write(left,4+u,2,4)
        yield from write(right,4+v,2,8)
        yield from write(both,4+left,4+right,14)
        yield from write(out,4+both,3,final)
        yield n,3,out

    socket,command,early = [active_cell_reuse.signature(cells[i]) for i in ports[:3]]
    labels,final = profiles(p)
    # s is first receipt, r is second. Ignore r when the second probe
    # gives no new information, even on branches originally timing out.
    delayed = {}
    perfect = {}
    for s in range(2):
        for r in range(2):
            a = 1-s
            b = (command>>s & 1) ^ (1-r)
            observed = not (early>>s & 1) and (socket>>s & 1)
            for q in range(2):
                delayed[s,r,q] = labels.get(4*a+2*(b if observed else 0)+q,0)
                perfect[s,r,q] = (a,b)[q] ^ drift

    bank = free[:7]
    clock,release = free[7:9]
    yield from write(clock,0,0,1)
    yield from write(release,4+clock,0,12)
    if early==3:
        # Both second probes are unused. Arrange an exact repeat before
        # switching release, so the same command works at both times.
        yield from write(bank[0],0,0,0)
        yield n,0,bank[0]
        yield n,1,bank[0]
        repeat = {(x,r,q):delayed[r,0,q] for x,r,q in delayed}
        yield from decoder(bank,0,repeat,final)
        yield n,2,release
        # Restore the old second-command function on an unused node.
        copy = next(i for i in range(n) if i not in free[:9])
        yield from write(copy,1,0,(command&1)+2*(command&2))
        # Keep the repeated probe in place until the new decoder ignores r.
        spare = [i for i in range(n) if i not in free[:9] and i!=copy][:7]
        yield from decoder(spare,2,delayed,final)
        yield n,1,copy
        live = set(spare+[clock,release,copy])
    else:
        # In the mixed case the delayed branch uses row one. Row zero
        # is constant across r and serves both ticks of the early branch.
        first = 2 if early==0 else 3-early
        values = {((first>>s)&1,r,q):v for (s,r,q),v in delayed.items()}
        yield from decoder(bank,first,values,final)
        yield n,2,release
        # Keep the original bug replayable. Only redirected selectors
        # actually use their signature representative.
        actual = rep[ports[1]] if ports[1] in free else ports[1]
        live = set(free[:9]+[actual if repair else rep[ports[1]]])
    yield n,0,clock
    spare = [i for i in range(n) if i not in live][:7]
    yield from decoder(spare,2,perfect,6)


def witness(case, drift=0, repair=True):
    kind,seed,nodes,wires = case
    p = tuple(map(tuple,nodes)),tuple(wires)
    masks = [measure(p,drift)]
    edits = []
    for item in construct(p,drift,repair):
        if masks[-1]==FULL:
            break
        for m in encode(p,item):
            p = variant(*p,m)
            edits.append(m)
            masks.append(measure(p,drift))
            if masks[-2] & ~masks[-1] or masks[-1]==FULL:
                break
        if len(masks)>1 and masks[-2] & ~masks[-1]:
            break
    return dict(kind=kind,seed=seed,early=active_cell_reuse.signature(nodes[wires[2]]),
                masks=masks,edits=edits,success=masks[-1]==FULL)


def replay(case,row,drift=0):
    kind,seed,nodes,wires = case
    n = len(nodes)
    x,y,table = nodes[wires[2]]
    early = sum((table//(2**(2*int(x==1 and r)+int(y==1 and r)))%2)<<r for r in range(2))
    def value():
        return sum(trial(nodes,wires,t,drift)[0]<<t for t in range(16))
    masks = [value()]
    for m in row["edits"]:
        if type(m)!=int or m not in range(n*(2*n+10)+4*(n-1)) or masks[-1]==FULL:
            raise EvidenceError("illegal or post-terminal edit")
        nodes,wires = change(nodes,wires,m)
        masks.append(value())
        if masks[-2] & ~masks[-1]:
            break
    check_replay(row,dict(kind=kind,seed=seed,early=early,masks=masks,
                          edits=row["edits"][:len(masks)-1],success=masks[-1]==FULL),"path")


def evidence(study):
    return dict(protocol(study),paths=[witness(c,repair=study!=STUDY) for c in cases(False)])


def verify(report, study):
    check_replay(report,evidence(study),"registered construction including failures")
    for c,row in zip(cases(True),report["paths"],strict=True):
        replay(c,row)
    return len(report["paths"])

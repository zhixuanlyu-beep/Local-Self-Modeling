"""A release selector may observe its input before the first query."""

from . import active_monotone_fold as base
from .active_cell_hold_reference import trial
from .active_cells import acquire, deploy, variant
from .active_cells_reference import change
from .evidence import check_replay
from .joint_emergence import protocol

ALIAS = "active-monotone-release-alias"
SIGN = "active-monotone-release-sign"


def cases(study,audit):
    for n in (20,21):
        for kind,seed,tree,ports in base.cases(audit,n):
            if kind!="tree" or seed>=64:
                continue
            for parent in (1,2):
                a = 5 if parent==1 else 3
                for mode in range(3):
                    cells = [list(row) for row in tree]
                    cells[parent][2] = 6
                    if study==SIGN:
                        cells[2*parent+1][2] = 9
                    if mode:
                        cells[a+1][0] = cells[a][0] if mode==1 else 4+a
                    yield f"{n}-{parent}-{mode}",seed,cells,[*ports[:2],parent,ports[3]]


def behavior(p,audit):
    if audit:
        return [[r["probes"],r["commands"]] for _,r in
                (trial(*p,t,0) for t in range(16))]
    cells,ports = p
    ready,frozen,issued = acquire(cells,ports)
    from .undifferentiated_cells import FULL, GOAL, EFFECT
    commands = deploy(cells,ports[3],frozen)^FULL^GOAL^EFFECT
    rows = []
    for t in range(16):
        probes = []
        for event in issued:
            probes.append([(v>>t)&1 for v in event])
            if len(probes)==1 and base.sharing.signature(cells[ports[2]])>>probes[0][2]&1:
                break
        rows.append([probes,[(commands>>t)&1] if ready>>t&1 else []])
    return rows


def legacy(c,audit):
    p = (c[2],c[3]) if audit else (tuple(map(tuple,c[2])),tuple(c[3]))
    if base.size(p)<=len(p[0])-7:
        return None
    before = behavior(p,audit)
    edits = []
    for item in base.fold(p,guard=False):
        for m in base.encode(p,item):
            edits.append(m)
            p = (change if audit else variant)(*p,m)
            after = behavior(p,audit)
            for t,(x,y) in enumerate(zip(before,after)):
                if x!=y:
                    return dict(edits=edits,task=t,before=x,after=y)
    return dict(edits=edits,task=None)


def evidence(study):
    return dict(protocol(study),runs=[dict(legacy=legacy(c,False),
                guarded=[base.witness(c,d) for d in (0,1)]) for c in cases(study,False)])


def verify(report,study):
    check_replay(report,evidence(study),"alias control")
    for c,row in zip(cases(study,True),report["runs"],strict=True):
        check_replay(row["legacy"],legacy(c,True),"release alias counterexample")
        for d,path in enumerate(row["guarded"]):
            base.replay(c,path,d)
    return 2*len(report["runs"])

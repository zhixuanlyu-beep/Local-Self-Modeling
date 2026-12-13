"""Probe low-address obstructions via exhaustive continuations from perfection."""

from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_hold import target
from .active_cell_persistence import compile_walk
from .erosion_address_trap import change, check_replay, protocol, reference, scalar
from .erosion_low_search import neighborhood
from .joint_emergence import ROOT
from .validation import read_validation

STUDY = "erosion-perfect-exits"


def assembly(cells,ports):
    release = ports[2]
    moves = [108+release-1] if release else []
    for i,(left,right,lut) in enumerate(cells):
        for field,value in enumerate((left,right)):
            if value:
                moves.append(20*i+8*field+value-1)
        if i!=release:
            moves.extend(20*i+16+b for b in range(4) if lut&(1<<b))
    moves.extend(100+4*i+x-1 for i,x in enumerate(ports) if x and i!=2)
    moves.extend(20*release+16+b for b in (3,2,1,0) if cells[release][2]&(1<<b))
    return moves


def replay(path,omit):
    p = ([[0,0,0] for _ in range(5)],[0]*4)
    table = old = 0
    events = []
    for move in path:
        next_p = change(*p,move)
        mask = scalar(next_p)
        j,table = reference(table,old,mask)
        if j is None:
            p,old = next_p,mask
        elif j!=omit:
            table ^= 1<<j
        events.append([move,mask,j,table])
    return p,events


def build(audit):
    selected = read_validation(ROOT/"results/active-cell-compact.json.gz")["groups"][0]["runs"][15]
    record = selected["epochs"][0]
    out = []
    with TemporaryDirectory() as folder:
        binary = compile_walk(folder,"erosion_exits_reference.cpp" if audit else "erosion_exits.cpp")
        for cells,ports in (target(5,0),(record["cells"],record["outputs"])):
            path = assembly(cells,ports)
            p,events = replay(path,0)
            check_replay(p,(list(map(list,cells)),list(ports)),"assembled circuit")
            check_replay([r[1:] for r in events],[[0,None,0]]*(len(path)-1)+[[65535,None,5]],"release")
            for omit in range(2):
                raw = check_output([binary,str(omit)],input=bytes(sum(p[0],[])+p[1]))
                levels = []
                for d,line in enumerate(raw.splitlines(),1):
                    count,*moves = map(int,line.split())
                    level = dict(count=count,paths=116**d)
                    if count:
                        check_replay(len(moves),d,"continuation depth")
                        final,trace = replay(path+moves,omit)
                        neighbors = neighborhood(final,trace[-1][3],True)
                        check_replay({j for _,j in neighbors},{omit},"uniform address")
                        check_replay(scalar(final)<65535,True,"failure")
                        level.update(events=trace[-d:],neighbors=neighbors)
                    levels.append(level)
                check_replay(len(levels),3,"all horizons")
                out.append(dict(omit=omit,assembly=events,levels=levels))
    return dict(protocol(STUDY),groups=out)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"perfect exits")
    return sum(level["paths"] for g in report["groups"] for level in g["levels"])

"""Check which restart obstructions can be entered without any veto."""

from hashlib import sha256
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_persistence import compile_walk
from .erosion_permission_bound import path, source, uniform
from .evidence import check_replay
from .joint_emergence import protocol

STUDY = "route-transfer-bypass"


def certificate(moves,j):
    p,events = path(moves)
    check_replay([e[2] for e in events],[None]*len(events),"no veto")
    return dict(path=moves,events=events,neighbors=uniform(p,events[-1][4],j))


def build(audit):
    suffix = "_reference.cpp" if audit else ".cpp"
    groups,exits = [],[]
    with TemporaryDirectory() as folder:
        binary = compile_walk(folder,"erosion_low"+suffix)
        for address in (0,3):
            runs = []
            best = []
            for seed in range(256):
                raw = check_output([binary,str(address),"0",str(seed),"8192"])
                events = raw[:-20]
                moves = [m for m,j in zip(events[::5],events[3::5],strict=True) if not j]
                runs.append(dict(seed=seed,steps=len(events)//5,accepted=len(moves),hit=bool(raw[-1]),
                                 program=list(raw[-20:-1]),table=events[-1],sha256=sha256(raw).hexdigest()))
                if raw[-1]:
                    if not best or len(moves)<len(best[0]):
                        best = []
                    if not best or len(moves)==len(best[0]):
                        best.append(moves)
            groups.append(dict(address=address,runs=runs,shortest=[certificate(m,address) for m in best]))
        binary = compile_walk(folder,"erosion_exits"+suffix)
        for g in source("erosion-perfect-exits")["groups"][::2]:
            prefix = [r[0] for r in g["assembly"]]
            p,_ = path(prefix)
            for address in (0,3):
                raw = check_output([binary,str(address),"accepted"],input=bytes(sum(p[0],())+p[1]))
                levels = []
                for line in raw.splitlines():
                    count,*tail = map(int,line.split())
                    levels.append(dict(count=count,witness=certificate(prefix+tail,address) if count else None))
                check_replay(len(levels),3,"all depths")
                exits.append(dict(address=address,levels=levels))
    return dict(protocol(STUDY),groups=groups,exits=exits)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"veto-free continuations")
    return sum(r["steps"] for g in report["groups"] for r in g["runs"])

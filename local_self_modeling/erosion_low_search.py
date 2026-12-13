"""Search for reachable failures that require a low-row permission."""

from hashlib import sha256
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_persistence import compile_walk
from .erosion_address_trap import (EDITS, change, check_replay, feedback, protocol,
                                   reference, scalar, score, variant)

STUDY = "erosion-low-search"


def neighborhood(program,table,audit):
    edit,measure,learn = (change,scalar,reference) if audit else (variant,score,feedback)
    old = measure(program)
    rows = []
    for i in EDITS:
        mask = measure(edit(*program,i))
        rows.append([mask,learn(table,old,mask)[0]])
    return rows


def witness(raw,address,clear):
    program = ([[0,0,0] for _ in range(5)],[0]*4)
    old = table = 0
    events = []
    for i in range(0,len(raw)-20,5):
        move = raw[i]
        child = change(*program,move)
        value = scalar(child)
        j,table = reference(table,old,value)
        if j is None:
            program,old = child,value
        elif clear and j!=address:
            table ^= 1<<j
        check_replay(list(raw[i:i+5]),[move,value%256,value//256,0 if j is None else j+1,table],
                     "scalar path")
        events.append([move,value,j,table])
    check_replay(list(raw[-20:]),sum(program[0],[])+program[1]+[1],"trapped circuit")
    rows = neighborhood(program,table,True)
    check_replay({j for _,j in rows},{address},"all edits blocked")
    check_replay(old<65535,True,"failure")
    return dict(events=events,neighbors=rows)


def build(audit):
    groups,controls = [],[]
    with TemporaryDirectory() as folder:
        binary = compile_walk(folder,"erosion_low_reference.cpp" if audit else "erosion_low.cpp")
        for address in (0,1):
            blank = ([[0,0,0] for _ in range(5)],[0]*4) if audit else (((0,0,0),)*5,(0,)*4)
            controls.append(neighborhood(blank,1<<address,audit))
            for clear in (0,1):
                runs = []
                best = None
                for seed in range(64):
                    raw = check_output([binary,str(address),str(clear),str(seed),"8192"])
                    count = (len(raw)-20)//5
                    runs.append(dict(seed=seed,count=count,code=list(raw[-20:-1]),table=raw[-21],
                                     trapped=bool(raw[-1]),sha256=sha256(raw).hexdigest()))
                    if raw[-1] and (best is None or len(raw)<len(best[1])):
                        best = seed,raw
                sample = dict(seed=best[0],**witness(best[1],address,clear)) if best else None
                groups.append(dict(address=address,clear=clear,runs=runs,witness=sample))
    return dict(protocol(STUDY),groups=groups,controls=controls)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"low address paths")
    return sum(row["count"] for g in report["groups"] for row in g["runs"])

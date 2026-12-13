"""Bind window permissions from actual veto events, starting with no usable rule."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_erosion import SEEDS
from .active_cell_paired import compile_walk, simulate
from .active_cell_paired_reference import replay
from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation

STUDY = "permission-origin"
RULES = ("direct","blind","shifted","no-write")
PAIRS = 131072


def bindings(words):
    return [[t,value] if t else None for t,value in zip(words[::2],words[1::2])]


def experiment(job):
    binary,reader,audit,n,arm,seed,limit,locked = job
    data = bytearray()
    run = (replay if audit else simulate)((binary,n,arm,seed,limit),stream=data)
    lines = check_output([reader,str(n),str(arm),str(seed),str(limit)],input=data).splitlines()
    for i,(line,epoch) in enumerate(zip(lines,run["epochs"],strict=True)):
        values = list(map(int,line.split()))
        check_replay(len(values),40,"event summary")
        if locked is not None:
            packed = data[19*i*limit:19*(i+1)*limit]
            del packed[18::19]
            check_replay(dict(epoch,sha256=sha256(packed).hexdigest()),locked["epochs"][i],"locked control")
        maps = [bindings(values[j:j+8]) for j in range(8,40,8)]
        epoch.update(eligible=values[:4],eroded=values[4:8],bindings=maps[0 if arm>=29 else arm-25])
        check_replay(sum(epoch["eroded"]),epoch["clears"],"effective erosion")
        if arm==25:
            epoch["fixed_history"] = dict(zip(RULES[:3],maps[:3]))
    return run


def certificate():
    from .erosion_permission_bound import path, source, uniform
    full = source("erosion-perfect-exits")["groups"][0]["assembly"]
    # Add bits 4..7 (maximum window), then hold transitions 3 and 1.
    moves = [e[0] for e in full]+[120,121,122,123,119,117,0,0]
    from .compact_loop_reference import blank,step
    state = blank()
    events = []
    for move in moves:
        state,ports = step(state,move,1,0)
        check_replay(ports[4]>>32&1,0,"no veto, permissions stay absent")
        events.append([move,ports[2]&65535,ports[4]&65535,ports[2]>>16&1,ports[5]])
    check_replay([x[1:4] for x in events[-2:]],[[65535,65535,0]]*2,"stable correct")
    p,entry = path([0,18,0])
    neighbors = uniform(p,entry[-1][4],2)
    return dict(stable=events,entry=entry,neighbors=neighbors)


def build(audit):
    base = read_validation(ROOT/"results/active-cell-erosion.json.gz")["groups"]
    groups = []
    with TemporaryDirectory() as f, TemporaryDirectory() as g, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(f,"active_paired_reference.cpp" if audit else "active_paired.cpp")
        reader = compile_walk(g,"permission_audit.cpp")
        for i,n in enumerate((5,8)):
            locked = base[3*i+2]
            check_replay(locked["rule"],"locked","paired baseline")
            check_replay([r["seed"] for r in locked["runs"]],list(SEEDS),"aligned inputs")
            for arm,name in enumerate(RULES,25):
                jobs = [(binary,reader,audit,n,arm,seed,PAIRS,
                         locked["runs"][j] if arm==28 else None) for j,seed in enumerate(SEEDS)]
                groups.append(dict(size=n,rule=name,runs=list(pool.map(experiment,jobs))))
    return dict(protocol(STUDY),groups=groups,certificate=certificate())


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"permission acquisition")
    return len(RULES)*2*len(SEEDS)*2*PAIRS*32

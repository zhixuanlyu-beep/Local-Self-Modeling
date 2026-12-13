"""Mutable window-indexed erosion and single-clear interventions."""

from concurrent.futures import ProcessPoolExecutor
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_erosion import SEEDS, certificate
from .active_cell_paired import compile_walk, simulate
from .active_cell_paired_reference import replay
from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation

STUDY = "active-cell-erosion-map"
PAIRS = 131072
RULES = ("window","empty-window","empty-reversed")


def hit(run):
    return all(e["idle"] is not None for e in run["epochs"])


def experiment(job):
    binary,reader,audit,n,arm,seed,limit,always = job
    def execute(suppress):
        raw = bytearray()
        row = (replay if audit else simulate)((binary,n,arm,seed,limit,0,suppress),stream=raw)
        counts = list(map(int,check_output([reader,str(n),str(arm),str(limit),str(suppress)],
                                           input=raw).split()))
        check_replay(len(counts),18,"permission counts and first event")
        for i,e in enumerate(row["epochs"]):
            e["blocked"] = counts[8*i:8*i+4]
            e["permitted"] = counts[8*i+4:8*i+8]
            down = sum(e["permitted"])-int(i*limit<suppress<=(i+1)*limit)
            check_replay(sum(e["blocked"])+sum(e["permitted"]),e["vetoes"],"all contradictions")
            check_replay([e["clears"],e["updates"][3]],[down,down],"effective clears")
        row["first"] = counts[-2:] if counts[-2] else None
        return row,raw

    result,original = execute(0)
    result["intervention"] = None
    if (always or hit(result)) and result["first"]:
        pair,address = result["first"]
        other,changed = execute(pair)
        offset = 18*(pair-1)+8+2*address
        check_replay(original[:offset],changed[:offset],"same history and veto")
        check_replay((original[offset],changed[offset]),(0,1),"one suppressed clear")
        check_replay(original[offset+1:18*pair],changed[offset+1:18*pair],"other predictions")
        result["intervention"] = other
    return result


def compare(runs,baseline):
    buckets = [[],[],[],[]]
    for row,old in zip(runs,baseline,strict=True):
        check_replay(row["seed"],old["seed"],"aligned seeds")
        buckets[int(hit(row))+2*int(hit(old))].append(row["seed"])
    return buckets


def maps(audit):
    rows = certificate(audit)
    # First retained pulse is one on an idle epoch. It clears bit 2.
    stable_gates = {i//2 & ~4 for i,row in enumerate(rows) if sum(x for _,x in row)<65536}
    stable = sorted({code>>4 for code in stable_gates})
    check_replay(stable,list(range(7,16)),"stable window words")
    def permissions(code):
        word = code>>4
        if code&15:
            return [word,0,0]
        return [word,word,int(f"{word:04b}"[::-1],2)]
    table = []
    for word in range(16):
        modes = {tuple(permissions(code)) for code in stable_gates if code>>4==word}
        check_replay(modes,{(word,0,0)} if word>=7 else set(),"post-hold map")
        table.append(list(next(iter(modes))) if modes else None)
    return dict(stable=stable,permissions=table)

def build(audit):
    source = read_validation(ROOT/"results/active-cell-erosion.json.gz")["groups"]
    groups = []
    with TemporaryDirectory() as f, TemporaryDirectory() as g, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(f,"active_paired_reference.cpp" if audit else "active_paired.cpp")
        reader = compile_walk(g,"erosion_map_audit.cpp")
        for i,n in enumerate((5,8)):
            for arm,name in enumerate(RULES,20):
                jobs = [(binary,reader,audit,n,arm,seed,PAIRS,False) for seed in SEEDS]
                runs = list(pool.map(experiment,jobs))
                paired = {source[j]["rule"]:compare(runs,source[j]["runs"]) for j in (3*i+1,3*i+2)}
                groups.append(dict(size=n,rule=name,runs=runs,paired=paired))
    return dict(protocol(STUDY),groups=groups,maps=maps(audit))


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"address-specific erosion")
    return sum(1+int(r["intervention"] is not None)
               for g in report["groups"] for r in g["runs"])*2*PAIRS*32

"""Matched forecast interventions with first decision disagreements."""

from concurrent.futures import ProcessPoolExecutor
from struct import iter_unpack, unpack_from
from tempfile import TemporaryDirectory

from .active_cell_paired import compile_walk, simulate
from .active_cell_paired_reference import replay
from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def divergence(fixed, other):
    # Compare trial masks, edit, gate, latch and decisions before the split.
    check_replay(len(fixed),len(other),"stream length")
    for i in range(0,len(fixed),18):
        check_replay(fixed[i:i+5],other[i:i+5],"actions")
        check_replay(fixed[i+6:i+8],other[i+6:i+8],"gate")
        if fixed[i+5]!=other[i+5]:
            old, trial, edit = unpack_from("<HHB",fixed,i)
            return dict(pair=i//18+1, old=old, trial=trial, edit=edit,
                        predictions=[unpack_from("<H",s,i+16)[0] for s in (fixed,other)],
                        kept=[fixed[i+5],other[i+5]])
    return None


def audit_split(fixed, other):
    def records(data):
        return iter_unpack("<HHBBBB8xH",data)
    for i,(f,o) in enumerate(zip(records(fixed),records(other),strict=True),1):
        check_replay(f[:3]+f[4:6],o[:3]+o[4:6],"common prefix")
        if f[3]!=o[3]:
            check_replay(f[6],f[0],"fixed protects previous successes")
            for r in (f,o):
                check_replay(r[3],int(not (r[6]&~r[1])),"forecast veto")
            return dict(pair=i,old=f[0],trial=f[1],edit=f[2],predictions=[f[6],o[6]],kept=[f[3],o[3]])
    return None


def compare(job):
    binary,n,seed,parent,audit = job
    runner, first = (replay,audit_split) if audit else (simulate,divergence)
    fixed, warm, cold = bytearray(),bytearray(),bytearray()
    def run(arm,trace):
        return runner((binary,n,arm,seed,131072),stream=trace)
    base = run(9,fixed)
    adaptation = run(10,warm)
    check_replay(run(7,cold),parent,"cold control")
    return dict(size=n, seed=seed, fixed=base["epochs"],warm=adaptation["epochs"],
                cold_split=first(fixed,cold),warm_split=first(fixed,warm))


def build(audit):
    source = read_validation(ROOT/"results/active-cell-forecast.json.gz")["groups"]
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder,"active_paired_reference.cpp" if audit else "active_paired.cpp")
        jobs = [(binary,n,s,source[index]["runs"][s],audit)
                for n,index in ((5,2),(8,6)) for s in range(32)]
        return dict(protocol("active-cell-forecast-control"), rows=list(pool.map(compare,jobs)))


def evidence():
    return build(False)


def verify(report):
    check_replay(len(report["rows"]),64,"all paired starts")
    check_replay(report,build(True),"first disagreement")
    return 64*3*2*4194304

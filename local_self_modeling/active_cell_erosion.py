"""Use the changing competition state to time prediction erosion."""

from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory

from .active_cell_paired import compile_walk, simulate
from .active_cell_paired_reference import replay
from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation

STUDY = "active-cell-erosion"
SEEDS = (*range(32),*range(256,320))


def groups(audit):
    result = []
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder,"active_paired_reference.cpp" if audit else "active_paired.cpp")
        for n in (5,8):
            for arm,name in enumerate(("empty","empty-wide","locked"),17):
                jobs = [(binary,n,arm,seed,131072) for seed in SEEDS]
                result.append(dict(size=n,rule=name,runs=list(pool.map(replay if audit else simulate,jobs))))
    return result


def release_counts(code,h):
    """Count first releases by post-competition code, merging common prefixes."""
    from collections import Counter
    paths = Counter({(code,h):1})
    ends = Counter()
    for t in range(16):
        active = Counter()
        match = int(t%8!=0 or code>=112)
        for (gate,held),count in paths.items():
            for success in (0,1):
                g,u = gate,held
                for x in (success,match):
                    u = (g>>(2*u+x))&1
                    if not u:
                        # All completions keep this gate until the edit.
                        ends[g] += count<<(15-t)
                        break
                    g &= ~(1<<(3-x))
                else:
                    active[g,u] += count
        paths = active
    return sorted([key,value] for key,value in ends.items())


def reference_counts(code,h):
    # After the first retained pulse, all later retained pulses must equal it.
    # A first switch releases even if the original hold row allowed both values.
    from collections import Counter
    ends = Counter()
    for first in (0,1):
        if not code & (1<<(2*h+first)):
            ends[code] += 32768
            continue
        after = code & ~(8 if first==0 else 4)
        match0 = int(code//16>=7)
        # A silent stream requires all 32 pulses to equal one.
        quiet = first==match0==1 and bool(code&8)
        ends[after] += 32768-int(quiet)
    return sorted([key,value] for key,value in ends.items())


def certificate(audit):
    rows = []
    for code in range(256):
        for h in (0,1):
            counts = (reference_counts if audit else release_counts)(code,h)
            quiet = 65536-sum(n for _,n in counts)
            check_replay(quiet,int(code>=112 and bool(code&8) and bool(code&(2<<(2*h)))),
                         "only perfect continuous hold")
            for gate,_ in counts:
                delta = gate^240
                if delta:
                    after = delta&(delta-1)
                    check_replay(after.bit_count()<(code^240).bit_count(),True,"rank drops")
            rows.append(counts)
    return rows


def lock(audit):
    from .active_cells import variant, acquire, deploy
    from .active_cells_reference import change
    from .active_cell_hold_reference import trial
    from .native_compact_forecast_reference import update
    if audit:
        program = ([[0,0,0] for _ in range(5)],[0]*4)
        def measure(p):
            return sum(trial(*p,i,0)[0]<<i for i in range(16))
        edit = change
    else:
        program = (((0,0,0),)*5,(0,)*4)
        def measure(p):
            ready,state,_ = acquire(*p)
            return ready & deploy(p[0],p[1][3],state)
        edit = variant
    table = 0
    path = []
    for move in (108,36,17):
        old = measure(program)
        program = edit(*program,move)
        mask = measure(program)
        prediction,veto,table = update(table,True,old,mask,1)
        check_replay(veto,0,"lock construction")
        path.append([move,prediction,mask,table])
    masks = [measure(edit(*program,m)) for m in range(116)]
    check_replay((table,65535 in masks),(14,False),"locked neighborhood")
    for candidate in masks:
        check_replay(update(table,True,mask,candidate,1),[65535,1,14],"permanent veto")
    return dict(path=path,masks=masks)


def assemble(data,audit):
    controls = [read_validation(ROOT/f"results/active-cell-compact{suffix}.json.gz")["groups"]
                for suffix in ("","-check")]
    paired = []
    for group in data:
        i = int(group["size"]==8)
        base = controls[0][6*i]["runs"]+controls[1][3*i+1]["runs"]
        buckets = [[],[],[],[]]
        for row,other in zip(group["runs"],base,strict=True):
            check_replay(row["seed"],other["seed"],"paired seed")
            a,b = (all(e["idle"] for e in r["epochs"]) for r in (row,other))
            buckets[int(a)+2*int(b)].append(row["seed"])
            strength = 0
            for epoch in row["epochs"]:
                plus,minus,up,down = epoch["updates"]
                check_replay((plus,minus),(up,epoch["vetoes"]),"opportunities")
                if group["rule"]=="locked":
                    check_replay(down,0,"no erosion")
                strength += up-down
                check_replay(strength,sum(epoch["strengths"]),"strength balance")
        paired.append(buckets)
    return dict(protocol(STUDY),groups=data,paired=paired,release=certificate(audit),lock=lock(audit))


def evidence():
    return assemble(groups(False),False)


def verify(report):
    check_replay(report,assemble(groups(True),True),"endogenous erosion")
    return 6*len(SEEDS)*2*131072*32

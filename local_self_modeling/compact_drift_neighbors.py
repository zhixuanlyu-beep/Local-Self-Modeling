"""Compare direct inverted neighbors to actual post-drift circuit changes."""

from hashlib import sha256
from struct import iter_unpack
from tempfile import TemporaryDirectory

from .active_cell_hold_reference import trial
from .active_cell_paired import compile_walk, simulate
from .active_cell_paired_reference import replay
from .active_cells import acquire, deploy, variant
from .active_cells_reference import change
from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation

STUDY = "compact-drift-neighbors"
PAIRS = 131072


def neighbors(epoch,degree,audit):
    cells,ports = epoch["cells"],epoch["outputs"]
    masks = []
    for edit in range(degree):
        if audit:
            nodes,wires = change(cells,ports,edit)
            mask = sum(trial(nodes,wires,t,1)[0]<<t for t in range(16))
        else:
            nodes,wires = variant(tuple(map(tuple,cells)),tuple(ports),edit)
            ready,frozen,_ = acquire(nodes,wires)
            mask = ready & (65535 ^ deploy(nodes,wires[3],frozen))
        masks.append(mask)
    return masks


def analyze(parent,degree,trace,masks):
    first,second = parent["epochs"]
    code = sum(v<<i for i,v in enumerate(first["strengths"]))
    altered = accepted = perfect = None
    prefix = []
    for pair,values in enumerate(iter_unpack("<HHBBBB5H",trace),1):
        a,b,edit,keep,gate,h,*tail = values
        next_code = sum(x<<j for j,x in enumerate(tail[:4]))
        event = [pair,edit,a,b,tail[4],code,next_code]
        if accepted is None:
            check_replay(a,0,"inverted incumbent")
            check_replay(b,masks[edit] if edit<degree else a,"direct trial")
            prefix.append([*event,keep,gate,h])
            if edit<degree and keep:
                accepted = event
        if code!=next_code and altered is None:
            altered = event
        if perfect is None and (b if keep else a)==65535:
            perfect = event
        code = next_code
    check_replay(code,sum(v<<i for i,v in enumerate(second["strengths"])),"terminal table")
    return dict(seed=parent["seed"],size=len(first["cells"]),masks=masks,
                direct=[i for i,m in enumerate(masks) if m==65535],
                first_update=altered,first_accepted=accepted,first_perfect=perfect,
                stable=second["idle"], prefix=prefix if accepted else None,
                prefix_count=len(prefix),prefix_sha256=sha256(trace[:18*len(prefix)]).hexdigest())


def build(audit):
    rows = []
    with TemporaryDirectory() as folder:
        binary = compile_walk(folder,"active_paired_reference.cpp" if audit else "active_paired.cpp")
        for name in ("active-cell-compact","active-cell-compact-check"):
            for group in read_validation(ROOT/f"results/{name}.json.gz")["groups"]:
                if group["rule"]!="bit-sticky":
                    continue
                n = group["size"]
                degree = n*(2*n+10)+4*(n-1)
                for parent in group["runs"]:
                    if parent["epochs"][0]["idle"] is None:
                        continue
                    data = bytearray()
                    run = replay if audit else simulate
                    got = run((binary,n,11,parent["seed"],PAIRS),stream=data)
                    check_replay(got,parent,"archived run")
                    masks = neighbors(parent["epochs"][0],degree,audit)
                    rows.append(analyze(parent,degree,data[18*PAIRS:],masks))
    return dict(protocol(STUDY),rows=rows)


def evidence():
    return build(False)


def verify(report):
    check_replay(len(report["rows"]),8,"all first-epoch hits")
    check_replay(report,build(True),"drift audit")
    return sum(len(r["masks"]) for r in report["rows"])

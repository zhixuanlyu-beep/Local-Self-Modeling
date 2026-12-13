"""Compose reduction costs and cross-check both native evidence streams."""

from collections import Counter
from hashlib import sha256

from .evidence import check_replay
from .framework_native import packet
from .framework_native_control import expose
from .joint_emergence import ROOT, protocol
from .native_bounded import erase
from .native_compact_lowering import verify as lowering
from .native_joint_emergence import reduce
from .native_validation import modules
from .validation import read_validation

STUDY = "native-compact-cost"


def compose(graph, erasures, audit_count=17):
    check_replay(set(erasures),{4},"four reductions per packet")
    check_replay({r[-1] for r in graph["selectors"]},{6},"uniform selector cost")
    counts = dict(graph["fanouts"])
    check_replay({(n,b) for n,b,_ in graph["copies"]},
                 {(n,b) for n in counts for b in range(2)},"complete fanout cases")
    for n,_,steps in graph["copies"]:
        check_replay(steps,6*n if n>1 else 0,"uniform replication cost")
    common = dict(select=6*graph["live"],replicate=6*sum(n*m for n,m in counts.items() if n>1),
                  erase=audit_count*erasures[0])
    return {name:dict(common,copy=row["copy"],unpack=row["open"],
                      total=sum(common.values())+row["copy"]+row["open"])
            for name,row in graph["orders"].items()}


def evidence(upstream):
    report = protocol(STUDY)
    paths = {}
    for name in ("native-compact-lowering","native-compact-forecast","native-compact-changes"):
        paths[name] = ROOT/f"results/{name}.json.gz"
    graph = read_validation(paths["native-compact-lowering"])
    lowering(graph,upstream)
    erasures = erase_cost(upstream,report["plan"]["revision"])
    costs = compose(graph,erasures)
    observed = Counter()
    discrepancies = []
    for name,path in paths.items():
        if name=="native-compact-lowering":
            continue
        for i,stream in enumerate(read_validation(path)["runs"]):
            for order,trial in stream["orders"].items():
                check_replay(trial["template"],graph["orders"][order]["digest"],"same template")
                for index,row in enumerate(trial["rows"]):
                    observed[order] += 1
                    if row[3]!=costs[order]["total"]:
                        discrepancies.append([name,i,order,index,row[3]])
    return dict(report,sources={n:sha256(p.read_bytes()).hexdigest() for n,p in paths.items()},
                erasures=erasures,costs=costs,observed=dict(observed),discrepancies=discrepancies)


def verify(report,upstream):
    check_replay(report,evidence(upstream),"cost recurrence")
    check_replay(report["observed"],dict(fifo=237,lifo=237),"all recorded blocks")
    check_replay(report["discrepancies"],[],"observed costs")
    return sum(report["observed"].values())


def erase_cost(upstream,revision):
    _,_,_,macros,fast = modules(upstream,revision,
                                extra=("lafont_ic_macro_builder","ic_fast_reducer"))
    erasures = []
    for bit in range(2):
        net = fast.FastNet()
        expose(net,macros,packet(net,macros,bit),"packet")
        erase(net,macros,"packet")
        erasures.append(reduce(net,"fifo")[0])
        check_replay((len(net.nodes),len(net.free),net.cycles),(0,0,0),"empty packet boundary")
    return erasures

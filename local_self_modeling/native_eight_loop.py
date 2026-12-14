"""Eight-cell sealed IC, including all probes, delayed goals and recovery."""

from concurrent.futures import ProcessPoolExecutor
from itertools import chain

from .compact_loop_reference import blank, step
from .evidence import check_replay
from .joint_emergence import protocol
from .native_compact_loop import (
    AUDIT, BODY, GATE, HISTORY, LATE, LEVELS, NOISE, OLD, PREDICTED,
    Loop, check_proposals, execute, labels,
)
from .native_loop_composition import netlist

STUDY = "native-eight-loop"


class Eight(Loop):
    width = 8
    program = labels("circuit",108)
    proposals = labels("edit",244)
    initial = (*BODY,*proposals,*NOISE,"drift")
    audit = (labels("before",56),labels("queried",64),
             (*OLD,"request","enabled",*PREDICTED,*labels("candidate",56),*labels("action",16)),
             labels("nextqueried",64),AUDIT[-1])
    state = (*program,*GATE,"held",*HISTORY,*LEVELS)
    inputs = tuple("in."+x for x in state)
    ports = (*inputs,*state,*initial,*chain.from_iterable(LATE),*chain.from_iterable(audit))


def formation():
    nodes = [(1,0,12),(4,0,12),(0,0,1),(6,0,12),
             (5,2,4),(4,2,8),(8,9,14),(10,3,9)]
    edits = []
    for i,(a,b,t) in enumerate(nodes):
        for k,x in enumerate((a,b)):
            if x:
                edits.append(26*i+11*k+x-1)
        if i!=3:
            edits.extend(26*i+22+k for k in range(4) if t>>k&1)
    edits.extend(208+7*k+x-1 for k,x in enumerate((2,1,3,7)))
    edits.extend([102,103])
    return [(m,1,0) for m in edits]


def schedule():
    # Fixed after scalar preflight. Execution does not consult the reference
    # machine or the network's decisions to choose the next proposal.
    edits = formation()
    edits.remove((224,1,0))
    return ([(224,1,0)] + edits +
            [(m,1,0) for m in (240,241,242,243,239,237,0,0)] +
            [(m,0,1) for m in (204,204,204,205,206,207)] +
            [(0,1,1)]*2)


def plan(corrected):
    stream = formation()
    if corrected:
        stream.remove((224,1,0))
        stream.insert(0,(224,1,0))
    formed = len(stream)
    stream += [(m,1,0) for m in (240,241,242,243,239,237,0,0)]
    stable = len(stream)
    p = blank(8)
    trace = []
    for event in stream:
        p,ports = step(p,*event)
        trace.append(ports)
    for m in range(204,208):
        for _ in range(5):
            stream.append((m,0,1))
            p,ports = step(p,*stream[-1])
            trace.append(ports)
            if ports[4]>>33:
                break
    for _ in range(2):
        stream.append((0,1,1))
        p,ports = step(p,*stream[-1])
        trace.append(ports)
    return stream,trace,formed,stable


def controls():
    stream,trace,formed,stable = plan(True)
    state = blank(8)
    rows = [("blank",state,0)]
    for i,event in enumerate(stream,1):
        state,_ = step(state,*event)
        if i==formed:
            rows.append(("formed",state,0))
        if i==stable:
            rows.extend([("stable",state,0),("inverted",state,1)])
        if i==len(stream):
            rows.extend([("restored",state,1),("returned",state,0)])
    graph,outputs = Eight.graph()
    _,cones = netlist(graph,outputs,Eight)
    return dict(gates=len(graph.gates),dependencies=cones,proposals=check_proposals(Eight,rows))


def assemble(orders):
    stream,trace,_,stable = plan(True)
    check_replay(schedule(),stream,"fixed proposals from preflight")
    failed,observed,_,_ = plan(False)
    for order in ("fifo","lifo"):
        rows = orders[order]["records"]
        check_replay([r["ports"] for r in rows],trace,"eight-cell scalar replay")
        for i in (stable-2,stable-1,len(stream)-2,len(stream)-1):
            check_replay([rows[i]["ports"][2]&131071,rows[i]["ports"][4]&65535],
                         [65535,65535],"perfect without requests")
        for row in rows:
            check_replay(row["remaining"],orders[order]["cells"]+3*len(Eight.state),"cleanup")
    check_replay(orders["fifo"]["template"],orders["lifo"]["template"],"same template")
    return dict(protocol(STUDY),amendment=protocol("native-eight-order"),
                preflight=dict(events=list(map(list,failed)),ports=observed),
                events=list(map(list,stream)),orders=orders,controls=controls())


def evidence(upstream):
    stream = schedule()
    revision = protocol(STUDY)["plan"]["revision"]
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = {o:pool.submit(execute,(upstream,revision,o,stream),Eight) for o in ("fifo","lifo")}
        return assemble({o:f.result() for o,f in jobs.items()})


def verify(report,upstream):
    check_replay(report,assemble(report["orders"]),"complete stages")
    check_replay(report,evidence(upstream),"native eight-cell run")
    return len(report["events"])

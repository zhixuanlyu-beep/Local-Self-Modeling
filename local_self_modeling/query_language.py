"""Reachability of new effect tables with frozen wiring and variable read time."""

from collections import deque

from .active_cell_hold_reference import trial
from .active_cells import acquire
from .erosion_permission_bound import source
from .evidence import check_replay
from .joint_emergence import protocol
from .undifferentiated_cells import FULL, update

STUDY = "query-language"
LIMIT = 100000


def winners():
    for group in source("active-cell-persistence")["groups"]:
        for row in group["runs"]:
            if row["score"]==16:
                yield row


def root(row):
    ready,frozen,_ = acquire(row["cells"],row["outputs"])
    check_replay(ready,FULL,"no timeout")
    return tuple(sum((x>>(4*b)&1)<<b for b in range(4)) for x in frozen)


def tick(cells,state,q,g=0):
    return tuple(x&15 for x in update(cells,state,0,q*15,g*15))


def language(row,limit=LIMIT):
    cells,output = row["cells"],row["outputs"][3]
    start = root(row)
    ids = {start:0}
    todo = deque([(start,"")])
    graph = []
    first,positive = [None]*16,[None]*16
    closed = True
    while todo:
        state,path = todo.popleft()
        zero,one = (tick(cells,state,0,g)[output] for g in (0,1))
        effect = zero if zero^one==15 else None
        if effect is not None and first[effect] is None:
            first[effect] = path
        links = []
        for bit in range(2):
            child = tick(cells,state,bit)
            word = path+str(bit)
            if child not in ids:
                if len(ids)==limit:
                    closed = False
                else:
                    ids[child] = len(ids)
                    todo.append((child,word))
            links.append(ids.get(child))
            x,y = (tick(cells,child,0,g)[output] for g in (0,1))
            if x^y==15 and positive[x] is None:
                positive[x] = word
        graph.append([list(state),zero,one,*links])
    return dict(size=len(cells),seed=row["seed"],closed=closed,graph=graph,
                first=first,nonempty=positive)


def scalar(cells,columns,q,g):
    out = [0]*len(cells)
    for body in range(4):
        inputs = [0,0,q,g]+[(x//2**body)%2 for x in columns]
        for i,(a,b,t) in enumerate(cells):
            out[i] += (t//(2**(2*inputs[a]+inputs[b]))%2)*2**body
    return tuple(out)


def audit(row,record):
    cells,wires = row["cells"],row["outputs"]
    frozen = [trial(cells,wires,b*4,0)[1]["frozen"] for b in range(4)]
    start = tuple(sum(bit*2**k for k,bit in enumerate(column)) for column in zip(*frozen))
    graph = record["graph"]
    check_replay(0<len(graph)<=LIMIT,True,"finite graph")
    states = {tuple(r[0]):i for i,r in enumerate(graph)}
    check_replay(len(states),len(graph),"unique joint states")
    check_replay(states.get(start),0,"initial joint state")
    def action(state):
        return [scalar(cells,state,0,g)[wires[3]] for g in (0,1)]
    def label(pair):
        return pair[0] if sum(pair)==15 else None
    # Process each level in lexicographic order. Every archived vertex
    # needs a path, and every edge must agree with the physical update.
    paths = {0:""}
    words = [None]*16
    closed = True
    for i,(raw,x,y,left,right) in enumerate(graph):
        check_replay(all(type(v) is int and 0<=v<=15 for v in raw),True,"four-bit columns")
        state = tuple(raw)
        check_replay(i in paths,True,"reachable vertex")
        check_replay([x,y],action(state),"both goals")
        for q,target in enumerate((left,right)):
            next_state = scalar(cells,state,q,0)
            expected = states.get(next_state)
            check_replay(target,expected,"query transition")
            word = paths[i]+str(q)
            effect = label(action(next_state))
            if effect is not None and words[effect] is None:
                words[effect] = word
            if target is None:
                check_replay(len(paths),LIMIT,"no premature truncation")
                closed = False
            elif target not in paths:
                check_replay(target,len(paths),"breadth-first order")
                paths[target] = word
    first = words.copy()
    initial = label(action(start))
    if initial is not None:
        first[initial] = ""
    for q in range(2):
        for later in range(2):
            state = scalar(cells,scalar(cells,start,q,0),later,0)
            check_replay(label(action(state)),(12,10)[q],"two-query projection")
    check_replay(record,dict(size=len(cells),seed=row["seed"],closed=closed,
                             graph=graph,first=first,nonempty=words),"effect language")


def evidence():
    return dict(protocol(STUDY),runs=[language(r) for r in winners()])


def verify(report):
    runs = report["runs"]
    check_replay(report,dict(protocol(STUDY),runs=runs),"language protocol")
    for row,record in zip(winners(),runs,strict=True):
        audit(row,record)
    return len(runs)

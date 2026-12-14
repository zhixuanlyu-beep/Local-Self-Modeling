"""Universal route learning when unvisited components may remain defective."""

from base64 import b64decode
from hashlib import sha256
from itertools import permutations, product

from .cycle_learning import graphs, orbit, predecessors
from .query_policy import adjacency, check_replay, frozen, protocol, receipts, source
from .validation import canonical_json

STUDY = "cycle-components"


def cycle_sets(g,audit):
    n = len(g)
    found = set()
    if audit:
        def explore(path):
            for v in g[path[-1]]:
                if v==path[0]:
                    found.add(frozenset(path))
                elif v not in path:
                    explore(path+[v])
        for v in range(n):
            explore([v])
    else:
        for length in range(2,n+1):
            for p in permutations(range(n),length):
                if all(y in g[x] for x,y in zip(p,p[1:]+p[:1])):
                    found.add(frozenset(p))
    return found


def examine(g,m,audit):
    n = len(g)
    goals = set(range(m))
    loops = cycle_sets(g,audit)
    good = {loop for loop in loops if goals<=loop}
    disjoint = any(a.isdisjoint(b) for a in good for b in loops-good)
    states = list(product(product(*g),range(n),range(m)))
    ids = {state:i for i,state in enumerate(states)}
    learned = set()
    stay,relocate = [],[]
    witness = None
    h = sha256()
    for i,(p,v,f) in enumerate(states):
        all_loops = {frozenset(orbit(p,u,audit)[1]) for u in range(n)}
        prefix,loop = orbit(p,v,audit)
        if all(goals<=s for s in all_loops):
            learned.add(i)
            # Continuing evaluation may move the query, but all later
            # states then have the same learned exits.
            keep = move = [i]
        elif f in prefix or f in loop:
            keep = [ids[p,f,(f+1)%m]]
            move = [ids[p,w,(f+1)%m] for w in range(n)]
            if witness is None and goals<=set(loop):
                witness = dict(exits=list(p),start=v,phase=f,cycle=loop,
                               missed=min(sorted(s) for s in all_loops if not goals<=s))
        else:
            children = set()
            for u in loop:
                for w in g[u]:
                    q = p[:u]+(w,)+p[u+1:]
                    children.add(ids[q,w,f])
            keep = move = sorted(children)
        stay.append(keep)
        relocate.append(move)
        h.update(canonical_json([i,keep,move]))
    counts = []
    for edges in (stay,relocate):
        reach = predecessors(edges,learned,audit)
        fail = predecessors(edges,set(range(len(states)))-reach,audit)
        counts.append(len(states)-len(fail))
    check_replay([x==len(states) for x in counts],
                 [bool(good) and not disjoint,bool(good)],"all initial assignments")
    check_replay(witness is not None,disjoint,"coexisting cycles")
    return dict(tasks=m,states=len(states),initial=len(learned),feasible=bool(good),
                disjoint=disjoint,witness=witness,stay=counts[0],relocate=counts[1],
                sha256=h.hexdigest())


def large(audit):
    graph = adjacency(9,audit)
    feedback = receipts(audit)
    prior = source("query-policy")["runs"][0]["epochs"][-1]["frozen"]
    rotors = bytearray(2)+bytearray(b64decode(prior["exits"],validate=True))
    original = frozen(graph,rotors,feedback,audit)
    check_replay(original,prior,"known learned route")
    loop, = original["cycles"]
    used = set(loop)
    a,b = next((v,w) for v in graph for w in graph[v] if v not in used and w not in used)
    rotors[a] = graph[a].index(b)
    rotors[b] = graph[b].index(a)
    altered = frozen(graph,rotors,feedback,audit)
    check_replay(altered["cycles"],sorted([loop,[a,b]]),"untouched learned cycle")
    check_replay(all(any(out[v]==255 for v in loop) for out in feedback),True,"all tasks from cycle")
    check_replay(any(r[0]<1022 for r in altered["tasks"]),True,"off-cycle failures")
    return dict(start=loop[0],pair=[a,b],altered=altered)


def build(audit):
    rows = [dict(size=n,mask=mask,**examine(g,m,audit))
            for n in (2,3,4) for mask,g in graphs(n) for m in sorted({2,n})]
    return dict(protocol(STUDY),rows=rows,query=large(audit))


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"arbitrary initial components and relocation")
    return sum(x["states"] for x in report["rows"])

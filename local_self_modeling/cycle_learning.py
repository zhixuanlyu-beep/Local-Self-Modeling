"""Learn a fixed route by editing only a repeatedly failing cycle."""

from collections import deque
from hashlib import sha256
from itertools import combinations, permutations, product
from random import Random
from struct import Struct

from .query_policy import adjacency, check_replay, cycles, frozen, protocol, receipts
from .validation import canonical_json

STUDY = "cycle-learning"
LIMIT = 100000
EVENT = Struct("<HBBHB")


def graphs(n):
    pairs = list(combinations(range(n),2))
    for mask in range(1<<len(pairs)):
        graph = [[] for _ in range(n)]
        for k,(x,y) in enumerate(pairs):
            if mask>>k&1:
                graph[x].append(y)
                graph[y].append(x)
        seen = {0}
        for _ in range(n-1):
            seen |= {u for v in seen for u in graph[v]}
        if len(seen)==n:
            yield mask,graph


def orbit(exits,v,audit):
    path = []
    if audit:
        # The nth successor is on the cycle. Recover the transient prefix
        # without using the first repeated vertex test.
        w = v
        for _ in exits:
            w = exits[w]
        loop = {w}
        while exits[w] not in loop:
            w = exits[w]
            loop.add(w)
        while v not in loop:
            path.append(v)
            v = exits[v]
        return path,[v]+follow(exits,exits[v],len(loop)-1)
    while v not in path:
        path.append(v)
        v = exits[v]
    i = path.index(v)
    return path[:i],path[i:]


def follow(exits,v,length):
    path = []
    for _ in range(length):
        path.append(v)
        v = exits[v]
    return path


def predecessors(edges,targets,audit):
    reached = set(targets)
    if audit:
        while True:
            new = {i for i,row in enumerate(edges) if not reached.isdisjoint(row)}
            if new<=reached:
                return reached
            reached |= new
    inverse = [[] for _ in edges]
    for i,row in enumerate(edges):
        for j in row:
            inverse[j].append(i)
    queue = deque(reached)
    while queue:
        for v in inverse[queue.popleft()]:
            if v not in reached:
                reached.add(v)
                queue.append(v)
    return reached


def classify(graph,audit):
    n = len(graph)
    legal = []
    targets = set()
    for exits in product(*graph):
        loop = set(orbit(exits,0,audit)[1])
        if not all(loop.intersection(orbit(exits,v,audit)[1]) for v in range(1,n)):
            continue
        if len(loop)==n:
            targets.add(exits)
        legal.append(exits)
    feasible = any(all(b in graph[a] for a,b in zip(p,p[1:]+p[:1]))
                   for p in permutations(range(n)))
    check_replay(bool(targets),feasible,"all singleton targets can share a cycle")
    states = list(product(legal,range(n),range(n)))
    index = {s:i for i,s in enumerate(states)}
    random,rotation = [],[]
    success = set()
    digest = sha256()
    for i,(exits,v,target) in enumerate(states):
        prefix,loop = orbit(exits,v,audit)
        if exits in targets:
            success.add(i)
            children = forced = [i]
        elif target in prefix or target in loop:
            children = forced = [index[exits,target,(target+1)%n]]
        else:
            # Waiting through any finite number of repeat failures leaves the
            # marked cycle intact. Never attempting a rewrite has probability 0.
            def child(w,u):
                updated = exits[:w]+(u,)+exits[w+1:]
                return index[updated,u,target]
            children = sorted({child(w,u) for w in loop for u in graph[w]})
            w = loop[0]
            ports = graph[w]
            forced = [child(w,ports[(ports.index(exits[w])+1)%len(ports)])]
        random.append(children)
        rotation.append(forced)
        digest.update(canonical_json([i,children,forced]))
    reachable = predecessors(random,success,audit)
    failed = predecessors(random,set(range(len(states)))-reachable,audit)
    deterministic = predecessors(rotation,success,audit)
    check_replay(len(failed),0 if feasible else len(states),"stochastic classification")
    witness = None
    if feasible and len(deterministic)<len(states):
        start = min(set(range(len(states)))-deterministic)
        pre,loop = orbit([r[0] for r in rotation],start,False)
        witness = dict(prefix=len(pre),path=[[list(states[k][0]),*states[k][1:]] for k in pre+loop+[loop[0]]])
    return dict(states=len(states),assignments=len(legal),feasible=feasible,initial=len(success),
                sure=len(states)-len(failed),deterministic=len(deterministic),
                witness=witness,sha256=digest.hexdigest())


def run(graph,observations,seed,descending):
    rng = Random(seed) if seed is not None else None
    rotors = bytearray(1024)
    marked = set()
    site = 2
    effect = 15 if descending else 0
    complete = trials = rewrites = changes = checkpoint = 0
    h = sha256()
    while trials<LIMIT:
        trials += 1
        value = observations[effect][site]
        old = rotors[site]
        attempt = False
        if value==255:
            target = site
            marked.clear()
            complete += 1
        else:
            if site in marked:
                attempt = rng is None or rng.randrange(2)==1
                if attempt:
                    rewrites += 1
                    ports = graph[site]
                    rotors[site] = (old+1)%len(ports) if rng is None else rng.randrange(len(ports))
                    changes += old!=rotors[site]
                    marked.clear()
            else:
                marked.add(site)
            target = graph[site][rotors[site]]
        h.update(EVENT.pack(site,value,effect,target,int(attempt)))
        site = target
        if value==255:
            effect = (effect+(-1 if descending else 1))%16
            if complete%16==0:
                if checkpoint==rewrites:
                    # Offline stopping test only. No information returns to
                    # the exit rule when a transient success fails this audit.
                    stats = frozen(graph,rotors,observations,False)
                    if all(r[0]==1022 for r in stats["tasks"]):
                        break
                checkpoint = rewrites
    stats = frozen(graph,rotors,observations,False)
    check_replay(len(stats["cycles"]),1,"single recurrent cycle after edits")
    return dict(seed=seed,descending=descending,trials=trials,completed=complete,rewrites=rewrites,
                changes=changes,end=site,sha256=h.hexdigest(),frozen=stats)


def replay(graph,observations,seed,descending):
    """Store destinations rather than rotor indices and stamp each failed walk."""
    rng = None if seed is None else Random(seed)
    exits = {v:p[0] for v,p in graph.items()}
    stamps = {}
    stamp = 1
    site = 2
    completed = rewrites = changes = last = 0
    digest = sha256()
    for t in range(1,LIMIT+1):
        f = (15-completed if descending else completed)%16
        observed = observations[f][site]
        edited = False
        if observed==255:
            dest = site
            completed += 1
            stamp += 1
        else:
            if stamps.get(site)==stamp:
                if rng is None or rng.choice((False,True)):
                    neighbors = graph[site]
                    old = exits[site]
                    if rng is None:
                        choices = iter(neighbors+neighbors[:1])
                        for item in choices:
                            if item==old:
                                break
                        exits[site] = next(choices)
                    else:
                        exits[site] = rng.choice(neighbors)
                    changes += old!=exits[site]
                    stamp += 1
                    rewrites += 1
                    edited = True
            else:
                stamps[site] = stamp
            dest = exits[site]
        digest.update(site.to_bytes(2,"little")+bytes((observed,f))+dest.to_bytes(2,"little")+bytes((edited,)))
        site = dest
        if observed==255 and completed%16==0:
            if last==rewrites:
                loop, = cycles([0,0]+list(exits.values()),True)
                if all(any(feedback[v]==255 for v in loop) for feedback in observations):
                    break
            last = rewrites
    rotors = bytes([0,0]+[p.index(exits[v]) for v,p in graph.items()])
    return dict(seed=seed,descending=descending,trials=t,completed=completed,rewrites=rewrites,
                changes=changes,end=site,sha256=digest.hexdigest(),
                frozen=frozen(graph,rotors,observations,True))


def build(audit):
    small = [dict(n=n,mask=mask,**classify(g,audit)) for n in range(2,5) for mask,g in graphs(n)]
    observations = receipts(audit)
    runs = []
    for reverse in (False,True):
        graph = adjacency(9,audit,reverse)
        check_replay(len(cycles([0,0]+[p[0] for p in graph.values()],audit)),1,"initial cycle")
        for desc,seed in product((False,True),(None,*range(16))):
            trial = replay if audit else run
            runs.append(dict(reverse=reverse,**trial(graph,observations,seed,desc)))
    return dict(protocol(STUDY),small=small,runs=runs)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"single-cycle learning")
    return sum(row["states"] for row in report["small"])

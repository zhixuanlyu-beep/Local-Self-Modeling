"""Use just one sampled action receipt to train a reusable local route."""

from hashlib import sha256
from itertools import product
from random import Random
from struct import Struct

from .cycle_learning import graphs, orbit, predecessors
from .query_policy import adjacency, check_replay, frozen, protocol, receipts
from .validation import canonical_json

STUDY = "cycle-receipts"
TRIALS = 100000
EVENT = Struct("<HBBBBH")


def expanded(graph,k,audit):
    n = len(graph)
    configurations = []
    goals = set()
    for exits in product(*graph):
        loops = {frozenset(orbit(exits,v,audit)[1]) for v in range(n)}
        if len(loops)==1:
            configurations.append(exits)
            if len(next(iter(loops)))==n:
                goals.add(exits)
    states = [(p,v,f,0,0) for p,v,f in product(configurations,range(n),range(n))]
    initial = len(states)
    ids = {s:i for i,s in enumerate(states)}
    edges = []
    success = set()
    digest = sha256()
    for i,(p,v,f,marks,streak) in enumerate(states):
        if p in goals:
            success.add(i)
        # On incorrect vertices both premature success and failure have
        # positive probability. At the correct vertex there is no failure.
        row = [(p,v,(f+(streak+1==k))%n,0,(streak+1)%k)]
        if v!=f:
            row.append((p,p[v],f,marks|1<<v,0))
            if marks & (1<<v):
                for u in graph[v]:
                    child = p[:v]+(u,)+p[v+1:]
                    row.append((child,u,f,0,0))
        out = []
        for s in row:
            if s not in ids:
                ids[s] = len(states)
                states.append(s)
            out.append(ids[s])
        edges.append(out)
        digest.update(canonical_json([list(p),v,f,marks,streak,out]))
    reached = predecessors(edges,success,audit)
    bad = predecessors(edges,set(range(len(states)))-reached,audit)
    check_replay(len(bad),0 if goals else len(states),"expanded single-receipt support")
    return dict(initial=initial,states=len(states),edges=sum(map(len,edges)),sure=len(states)-len(bad),
                sha256=digest.hexdigest())


def trace(graph,feedback,threshold,seed,audit):
    rng,coins = Random(seed),Random(seed+10000)
    marked = set()
    stamp = [0]*1024
    generation = 1
    rotors = bytearray(1024)
    destinations = [0,0]+[v[0] for v in graph.values()]
    # No coverage or task identity is passed to the update. These columns
    # are computed solely by the external simulator and the offline audit.
    effects = [-1]*1024
    for f,outcomes in enumerate(feedback):
        for v in graph:
            if outcomes[v]==255:
                effects[v] = f
    h = sha256()
    first = None
    site = 2
    f = streak = switches = errors = edits = attempts = 0
    for step in range(1,TRIALS+1):
        test = rng.choice(range(8)) if audit else rng.randrange(8)
        success = feedback[f][site]>>test&1
        before = site
        current = f
        request = False
        if success:
            generation += 1
            marked.clear()
            streak += 1
            if streak==threshold:
                switches += 1
                errors += feedback[f][site]!=255
                f = (f+1)%16
                streak = 0
        else:
            streak = 0
            repeat = stamp[site]==generation if audit else site in marked
            if repeat:
                request = coins.choice((False,True)) if audit else coins.randrange(2)==1
                if request:
                    generation += 1
                    marked.clear()
                    attempts += 1
                    choices = graph[site]
                    old = destinations[site]
                    if audit:
                        destinations[site] = coins.choice(choices)
                        rotors[site] = choices.index(destinations[site])
                    else:
                        rotors[site] = coins.randrange(len(choices))
                        destinations[site] = choices[rotors[site]]
                    if old!=destinations[site]:
                        check_replay(first,None,"universal learned policy stays fixed")
                        edits += 1
                        found = 0
                        node = site
                        while True:
                            if effects[node]>=0:
                                found |= 1<<effects[node]
                            node = destinations[node]
                            if node==site:
                                break
                        if found==65535:
                            first = step
            else:
                if audit:
                    stamp[site] = generation
                else:
                    marked.add(site)
            site = destinations[site] if audit else graph[site][rotors[site]]
        h.update(EVENT.pack(before,current,test,success,int(request),site))
    certificate = frozen(graph,rotors,feedback,audit)
    check_replay(first is not None,all(x[0]==1022 for x in certificate["tasks"]),"final coverage")
    return dict(seed=seed,k=threshold,switches=switches,premature=errors,attempts=attempts,edits=edits,
                first=first,end=site,sha256=h.hexdigest(),frozen=certificate)


def build(audit):
    small = [dict(n=n,mask=mask,k=k,**expanded(g,k,audit))
             for n in (2,3) for mask,g in graphs(n) for k in (1,2)]
    graph = adjacency(9,audit)
    feedback = receipts(audit)
    runs = [trace(graph,feedback,k,s,audit) for k in (1,4,16,64) for s in range(16)]
    return dict(protocol(STUDY),small=small,runs=runs)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"single-task learning and premature switches")
    return len(report["runs"])*TRIALS

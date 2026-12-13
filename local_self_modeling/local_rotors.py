"""Local exit counters with no prescribed path between vertices."""

from collections import Counter
from hashlib import sha256
from itertools import product
from math import isqrt
from struct import Struct

from .joint_emergence import EDITS, SIZE, protocol
from .joint_emergence_reference import score_table, unpack
from .query_acquisition import check_replay, graph_responses, responses, source, winners

STUDY = "local-rotors"
BUDGET = 6000000


def bound(edges,diameter):
    return 2*edges*(diameter+2*(isqrt(edges*diameter)+1))


def adjacency(limit,audit,reverse=False):
    result = {}
    for x in range(2,2**(limit+1)):
        if audit:
            word = bin(x)[3:]
            options = [word[:i]+str(1-int(c))+word[i+1:] for i,c in enumerate(word)]
            if len(word)>1:
                options.append(word[:-1])
            if len(word)<limit:
                options.extend([word+"0",word+"1"])
            targets = [int("1"+w,2) for w in options]
        else:
            n = x.bit_length()-1
            targets = [x^(1<<i) for i in range(n)]
            if n>1:
                targets.append(x//2)
            if n<limit:
                targets.extend([2*x,2*x+1])
        result[x] = sorted(targets,reverse=reverse)
    return result


def cover(graph,start,positions,audit):
    pending = set(graph)
    v = start
    path = []
    guard = bound(sum(map(len,graph.values()))//2,len(graph)-1)
    while pending:
        if len(path)>guard:
            raise AssertionError('rotor cover bound exceeded')
        pending.discard(v)
        path.append(v)
        if not pending:
            break
        ports = graph[v]
        if audit:
            k = positions[v]
            positions[v] = 0 if k==len(ports)-1 else k+1
            v = ports[k]
        else:
            child = ports[positions[v]]
            positions[v] = (positions[v]+1)%len(ports)
            v = child
    return path


def tiny(audit):
    graph = adjacency(2,audit)
    hist = Counter()
    largest = None
    for config in product(*(range(len(ports)) for ports in graph.values())):
        for start in graph:
            path = cover(graph,start,dict(zip(graph,config)),audit)
            for target in graph:
                hist[path.index(target)] += 1
            if largest is None or len(path)>len(largest["path"]):
                largest = dict(initial=list(config),path=path)
    return dict(cases=sum(hist.values()),times=[hist[i] for i in range(len(largest["path"]))],
                worst=largest)


def frozen_step(start,neighbors):
    trace = []
    while start not in trace:
        trace.append(start)
        start = neighbors(start)
    return trace+[start]


def queries(reverse,audit,command_tables,parent):
    graph = adjacency(9,audit,reverse)
    positions = dict.fromkeys(graph,0)
    first = cover(graph,2,positions,audit)
    second = cover(graph,first[-1],positions,audit)
    path = first[:-1]+second
    frozen = frozen_step(2,lambda v:graph[v][0])
    times = []
    for table,record in zip(command_tables,parent,strict=True):
        # Holding on success consumes no departure. After reversal the
        # formerly successful vertex is examined again before advancing.
        reached = [[] for _ in range(16)]
        for i,v in enumerate(path):
            action = table[v-2]
            if (action&15)+(action>>4)==15:
                reached[action&15].append(i)
        tests = []
        for f,found in enumerate(reached):
            check_replay(bool(found),record["tests"][f][0][1] is not None,"same task coverage")
            initial = found[0] if found else None
            recovery = None
            if found and reached[15-f]:
                recovery = next(t-initial+1 for t in reached[15-f] if t>=initial)
            tests.append([initial+1 if found else None,recovery])
        times.append(dict(size=record["size"],seed=record["seed"],tests=tests,
                          fixed=sorted({table[v-2]&15 for v in frozen
                                        if (table[v-2]&15)+(table[v-2]>>4)==15})))
    edges = sum(map(len,graph.values()))//2
    return dict(reverse=reverse,edges=edges,bound=bound(edges,17),frozen=frozen,
                bits=sum((len(row)-1).bit_length() for row in graph.values()),
                path=path,split=len(first),visits=[v for _,v in sorted(Counter(path[:-1]).items())],
                runs=times)


def joint(profile,scores,reverse,audit):
    if audit:
        masks = [k*4**i for i in (8,7,6) for k in (1,2,3)]+[2**i for i in range(12)]
    else:
        masks = list(EDITS)
    if reverse:
        masks.reverse()
    pointer = bytearray(SIZE)
    site = 0
    epochs = []
    pack = Struct("<IBI").pack
    for goal in (16,0):
        visited = bytearray(SIZE)
        digest = sha256()
        for i in range(BUDGET+1):
            visited[site] = 1
            if scores[site]==goal or i==BUDGET:
                break
            k = pointer[site]
            if audit:
                child = site^masks[k]
                pointer[site] = k+1 if k<20 else 0
            else:
                pointer[site] = (k+1)%21
                child = site^masks[k]
            digest.update(pack(site,k,child))
            site = child
        epochs.append(dict(site=site,success=scores[site]==goal,departures=i,
                           distinct=sum(visited),actions=(i+1)*16,sha256=digest.hexdigest(),
                           rotors=sha256(pointer).hexdigest()))
        if scores[site]!=goal:
            break
    return dict(profile=profile,reverse=reverse,epochs=epochs,
                frozen=frozen_step(0,lambda x:x^masks[0]))


def build(audit):
    words = [bin(i)[3:] for i in range(2,1024)]
    if audit:
        commands = [graph_responses(r["graph"],words) for r in source("query-language")["runs"]]
    else:
        commands = [responses(r,words) for r in winners()]
    parent = source("query-ring")["runs"]
    scores = source("joint-emergence")["profiles"]
    full = []
    for profile in ("standard","repaired","blocked"):
        table = score_table(profile) if audit else unpack(scores[profile]["scores"],SIZE)
        for reverse in (False,True):
            full.append(joint(profile,table,reverse,audit))
    return dict(protocol(STUDY),small=tiny(audit),joint=full,bound=bound(SIZE*21//2,15),
                queries=[queries(rev,audit,commands,parent) for rev in (False,True)])


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"local counters and failed visit paths")
    return report["small"]["cases"]

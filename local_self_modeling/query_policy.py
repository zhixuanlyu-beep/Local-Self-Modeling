"""Test whether locally corrected exits keep working when editing stops."""

from base64 import b64encode
from collections import deque
from hashlib import sha256
from struct import Struct, pack

from .local_rotors import adjacency
from .query_acquisition import check_replay, graph_responses, protocol, responses, source, winners

STUDY = "query-policy"
BUDGET = 25000
BLOCK = Struct("<HBHB")


def receipts(audit):
    words = [bin(i)[3:] for i in range(2,1024)]
    if audit:
        row, = [r for r in source("query-language")["runs"] if r["size"]==5 and r["seed"]==161]
        actions = graph_responses(row["graph"],words)
        return [bytes([0,0]+[sum(int((a>>(4*g+b)&1)==(g^(f>>b&1)))<<(2*b+g)
                                for b in range(4) for g in range(2)) for a in actions])
                for f in range(16)]
    row, = [r for r in winners() if len(r["cells"])==5 and r["seed"]==161]
    actions = responses(row,words)
    # Interleave the two physical goals for each body.
    def interleave(x):
        return sum(((x>>(4*g+b))&1)<<(2*b+g) for b in range(4) for g in range(2))
    return [bytes([0,0]+[interleave(a^((f<<4)|(15-f))) for a in actions]) for f in range(16)]


def cycles(edges,audit):
    if audit:
        incoming = [0]*len(edges)
        for v in edges[2:]:
            incoming[v] += 1
        pending = [v for v in range(2,len(edges)) if not incoming[v]]
        while pending:
            child = edges[pending.pop()]
            incoming[child] -= 1
            if not incoming[child]:
                pending.append(child)
        seen = {v for v in range(2,len(edges)) if not incoming[v]}
    else:
        seen = set()
    found = []
    for v in range(2,len(edges)):
        trail = {}
        while v not in seen and v not in trail:
            trail[v] = len(trail)
            v = edges[v]
        if v in trail:
            loop = list(trail)[trail[v]:]
            k = loop.index(min(loop))
            found.append(loop[k:]+loop[:k])
        seen.update(trail)
    return sorted(found)


def ranks(edges,success,audit):
    # Count checks including the first successful test. Zero means unreachable.
    result = [int(x==255) for x in success]
    if audit:
        parents = [[] for _ in edges]
        queue = deque()
        for v in range(2,len(edges)):
            parents[edges[v]].append(v)
            if result[v]:
                queue.append(v)
        while queue:
            v = queue.popleft()
            for p in parents[v]:
                if not result[p]:
                    result[p] = result[v]+1
                    queue.append(p)
    else:
        for v in range(2,len(edges)):
            stack = []
            while not result[v]:
                result[v] = -1
                stack.append(v)
                v = edges[v]
            steps = result[v]
            for p in reversed(stack):
                if steps>0:
                    steps += 1
                    result[p] = steps
        result = [max(x,0) for x in result]
    return result[2:]


def frozen(graph,rotors,observations,audit):
    edges = [0,0]+[ports[rotors[v]] for v,ports in graph.items()]
    loops = cycles(edges,audit)
    rows = []
    digest = sha256()
    for success in observations:
        times = ranks(edges,success,audit)
        missing = [i for i,loop in enumerate(loops) if all(success[v]!=255 for v in loop)]
        check_replay(0 in times,bool(missing),"failure iff a recurrent cycle misses the task")
        rows.append([len(times)-times.count(0),max(times),len(missing),missing[0] if missing else None])
        digest.update(pack(f"<{len(times)}H",*times))
    return dict(exits=b64encode(rotors[2:]).decode(),cycles=loops,tasks=rows,sha256=digest.hexdigest())


def attempt(graph,rotors,start,feedback,rule,audit):
    seen = set() if audit else bytearray(1024)
    digest = sha256()
    site = start
    changes = 0
    for t in range(1,BUDGET+1):
        receipt = feedback[site]
        if receipt==255:
            digest.update(BLOCK.pack(site,receipt,site,rotors[site]))
            break
        ports = graph[site]
        old = rotors[site]
        if audit:
            k = old
            if rule=="repeat" and site in seen:
                k = (k+1)%len(ports)
            child = ports[k]
            rotors[site] = (old+1)%len(ports) if rule=="always" else k
            seen.add(site)
        else:
            change = rule=="repeat" and seen[site]
            if change or rule=="always":
                rotors[site] = (old+1)%len(ports)
            child = ports[rotors[site] if change else old]
            seen[site] = 1
        changes += rotors[site]!=old
        digest.update(BLOCK.pack(site,receipt,child,rotors[site]))
        site = child
    return dict(start=start,end=site,success=receipt==255,trials=t,changes=changes,
                sha256=digest.hexdigest())


def train(observations,rule,reverse,descending,audit):
    graph = adjacency(9,audit,reverse)
    rotors = bytearray(1024)
    site = 2
    epochs = []
    for _ in range(64):
        runs = []
        for i in range(16):
            f = 15-i if descending else i
            row = attempt(graph,rotors,site,observations[f],rule,audit)
            runs.append(dict(effect=f,**row))
            site = row["end"]
            if not row["success"]:
                break
        epochs.append(dict(runs=runs,frozen=frozen(graph,rotors,observations,audit)))
        if not runs[-1]["success"]:
            break
    return dict(rule=rule,reverse=reverse,descending=descending,epochs=epochs)


def build(audit):
    observations = receipts(audit)
    runs = [train(observations,rule,rev,desc,audit) for rule in ("repeat","always","fixed")
            for rev in (False,True) for desc in (False,True)]
    return dict(protocol(STUDY),runs=runs)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"learned exit histories and frozen reachability")
    return sum(len(e["runs"]) for r in report["runs"] for e in r["epochs"])

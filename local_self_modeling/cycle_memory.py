"""Independent control of silent task switches and erasure of failed-visit marks."""

from hashlib import sha256
from random import Random

from .cycle_receipts import EVENT, TRIALS, adjacency, check_replay, frozen, protocol, receipts
from .query_policy import source

STUDY = "cycle-memory"
LEVELS = (1,4,16,64)


def run(graph,feedback,contexts,seed,k,h,observer=None):
    coins = Random(seed+10000)
    marks = set()
    rotors = bytearray(1024)
    exits = [0,0]+[ports[0] for ports in graph.values()]
    labels = [0]*1024
    for f,row in enumerate(feedback):
        for v in graph:
            if row[v]==255:
                labels[v] |= 1<<f
    digest = sha256()
    site = 2
    task = learner = teacher = switches = errors = edits = attempts = 0
    first = None
    covered = False
    losses = later = 0
    for t,b in enumerate(contexts,1):
        before = site
        f = task
        success = feedback[f][site]>>b&1
        request = 0
        if observer is not None:
            h = observer(site,success)
            digest.update(bytes((h,)))
        if success:
            learner = min(64,learner+1)
            if learner>=h:
                marks.clear()
            teacher += 1
            if teacher==k:
                switches += 1
                errors += feedback[f][site]!=255
                task = (f+1)%16
                teacher = 0
        else:
            teacher = learner = 0
            if site not in marks:
                marks.add(site)
            elif coins.randrange(2):
                attempts += 1
                request = 1
                marks.clear()
                index = coins.randrange(len(graph[site]))
                if index!=rotors[site]:
                    edits += 1
                    later += first is not None
                    rotors[site] = index
                    exits[site] = graph[site][index]
                    # The edited vertex was on the only cycle. Its new orbit
                    # returns to itself. Audit this orbit without steering.
                    found = labels[site]
                    node = exits[site]
                    while node!=site:
                        found |= labels[node]
                        node = exits[node]
                    losses += covered and found!=65535
                    covered = found==65535
                    if first is None and covered:
                        first = t
            site = exits[site]
        digest.update(EVENT.pack(before,f,b,success,request,site))
    return dict(seed=seed,k=k,h=h,switches=switches,premature=errors,attempts=attempts,
                edits=edits,first=first,later=later,losses=losses,end=site,sha256=digest.hexdigest(),
                frozen=frozen(graph,rotors,feedback,False))


def replay(graph,feedback,contexts,seed,k,h,observer=None):
    coins = Random(10000+seed)
    dest = [0,0]+[ports[0] for ports in graph.values()]
    stamps = [0]*len(dest)
    epoch = 1
    position = 2
    last_failure = completed = premature = rewrites = replacements = 0
    first = None
    lost = after = 0
    valid = False
    digest = sha256()
    mapping = {v:next((1<<i for i in range(16) if feedback[i][v]==255),0) for v in graph}
    for t,b in enumerate(contexts,1):
        f = completed%16
        old = position
        win = (feedback[f][old]//(2**b))%2
        rewrite = False
        if observer is not None:
            h = observer(old,win)
            digest.update(bytes((h,)))
        if not win:
            last_failure = t
            if stamps[old]!=epoch:
                stamps[old] = epoch
            elif coins.choice((False,True)):
                epoch += 1
                rewrite = True
                rewrites += 1
                proposed = coins.choice(graph[old])
                if dest[old]!=proposed:
                    dest[old] = proposed
                    replacements += 1
                    after += first is not None
                    path = set()
                    v = old
                    while v not in path:
                        path.add(v)
                        v = dest[v]
                    if v!=old:
                        raise AssertionError("edited a transient vertex")
                    mask = 0
                    for v in path:
                        mask |= mapping[v]
                    if mask==65535 and first is None:
                        first = t
                    lost += valid and mask!=65535
                    valid = mask==65535
            position = dest[old]
        else:
            if t-last_failure>=h:
                epoch += 1
            if (t-last_failure)%k==0:
                completed += 1
                premature += feedback[f][old]!=255
        digest.update(old.to_bytes(2,"little")+bytes((f,b,win,rewrite))+position.to_bytes(2,"little"))
    pointers = bytes([0,0]+[p.index(dest[v]) for v,p in graph.items()])
    return dict(seed=seed,k=k,h=h,switches=completed,premature=premature,attempts=rewrites,
                edits=replacements,first=first,later=after,losses=lost,end=position,
                sha256=digest.hexdigest(),frozen=frozen(graph,pointers,feedback,True))


def build(audit):
    old = {(r["k"],r["seed"]):r for r in source("cycle-receipts")["runs"]}
    graph = adjacency(9,audit)
    feedback = receipts(audit)
    rows = []
    for seed in range(16):
        rng = Random(seed)
        contexts = bytes(rng.choice(range(8)) if audit else rng.randrange(8) for _ in range(TRIALS))
        for k in LEVELS:
            for h in LEVELS:
                row = (replay if audit else run)(graph,feedback,contexts,seed,k,h)
                if h==1:
                    prior = old[k,seed]
                    check_replay({key:row[key] for key in prior},prior,"matched baseline")
                if h<=k:
                    check_replay(row["later"],0,"no edits after full coverage")
                rows.append(row)
    return dict(protocol(STUDY),runs=rows)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"mark retention interventions")
    return TRIALS*len(report["runs"])

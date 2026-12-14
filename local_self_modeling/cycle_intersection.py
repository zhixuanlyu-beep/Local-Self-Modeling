"""Test for a missing task by intersecting failures across an entire circuit."""

from hashlib import sha256
from random import Random

from .cycle_memory import LEVELS, TRIALS, adjacency, check_replay, frozen, protocol, receipts, source
from .query_policy import cycles

STUDY = "cycle-intersection"


class Learner:
    def __init__(self, graph, seed, clocks):
        self.graph = graph
        self.coins = Random(seed + 10000)
        self.anchor = self.site = 2
        self.rotor = bytearray(1024)
        self.permit = False
        self.clocks = clocks
        self.phase = [0]*len(clocks)
        self.run = [0]*len(clocks)
        self.records = [[0]*1024 for _ in clocks]
        self.common = [65535]*len(clocks)

    def step(self, bit):
        if bit:
            for i, delay in enumerate(self.clocks):
                self.run[i] += 1
                if self.run[i] == delay:
                    self.phase[i] = (self.phase[i]+1)%16
                    self.run[i] = 0
            return False, False, False
        v = self.site
        ports = self.graph[v]
        attempt = self.permit and bool(self.coins.randrange(2))
        old = self.rotor[v]
        if attempt:
            self.rotor[v] = self.coins.randrange(len(ports))
            self.permit = False
            self.anchor = v
            self.common = [65535]*len(self.clocks)
        for i, record in enumerate(self.records):
            self.run[i] = 0
            record[v] |= 1 << self.phase[i]
            self.common[i] &= record[v]
        self.site = ports[self.rotor[v]]
        proof = False
        if self.site == self.anchor:
            proof = all(self.common)
            self.permit |= proof
            self.common = [65535]*len(self.clocks)
        return attempt, old != self.rotor[v], proof


class Audit:
    """Reconstruct laps from departure lists and intersect explicit phase sets."""

    def __init__(self, graph, seed, clocks):
        self.graph = graph
        self.dest = {v: ports[0] for v, ports in graph.items()}
        self.coins = Random(10000 + seed)
        self.site = 2
        self.path = []
        self.pending = False
        self.streak = 0
        self.seen = {j: {} for j in clocks}
        self.passed = dict.fromkeys(clocks, 0)

    def step(self, bit):
        if bit:
            self.streak += 1
            for j in self.seen:
                if self.streak % j == 0:
                    self.passed[j] += 1
            return False, False, False
        self.streak = 0
        v = self.site
        for j, table in self.seen.items():
            table.setdefault(v, set()).add(self.passed[j] % 16)
        before = self.dest[v]
        replace = self.pending and self.coins.choice((False, True))
        if replace:
            self.path.clear()
            self.pending = False
            self.dest[v] = self.coins.choice(self.graph[v])
        self.path.append(v)
        self.site = self.dest[v]
        found = False
        if self.site == self.path[0]:
            found = all(set.intersection(*(table[u] for u in self.path))
                        for table in self.seen.values())
            if found:
                self.pending = True
            self.path.clear()
        return replace, before != self.site, found

    @property
    def rotor(self):
        return bytes([0, 0]+[ports.index(self.dest[v]) for v, ports in self.graph.items()])


def trial(graph, feedback, contexts, seed, k, mode, audit, controller=None):
    cls = controller or (Audit if audit else Learner)
    agent = cls(graph, seed, (k,) if mode=="given" else LEVELS)
    digest = sha256()
    first = None
    switches = premature = attempts = edits = proofs = streak = 0
    # External monitor only. A cycle containing every label is absorbing.
    labels = {v: next(i for i, row in enumerate(feedback) if row[v]==255) for v in graph}
    for t, b in enumerate(contexts, 1):
        f = switches % 16
        v = agent.site
        mask = feedback[f][v]
        bit = int(bool(mask & (1 << b))) if audit else (mask >> b) & 1
        attempt, changed, proof = agent.step(bit)
        if audit:
            if bit and (t-streak)%k == 0:
                switches += 1
                premature += mask != 255
            if not bit:
                streak = t  # time of last failure
        else:
            streak = streak+1 if bit else 0
            if streak == k:
                switches += 1
                premature += mask != 255
                streak = 0
        attempts += attempt
        proofs += proof
        if first is not None and (proof or attempt or changed):
            raise AssertionError("permission after coverage")
        if changed:
            edits += 1
            node = v
            observed = set()
            while True:
                observed.add(labels[node])
                node = agent.dest[node] if audit else graph[node][agent.rotor[node]]
                if node == v:
                    break
            if len(observed) == 16:
                first = t
        digest.update(v.to_bytes(2,"little")+bytes((f,b,bit,attempt,changed,proof))
                      +agent.site.to_bytes(2,"little"))
    final = frozen(graph, agent.rotor, feedback, audit)
    check_replay(all(r[0]==1022 for r in final["tasks"]), first is not None, "frozen route")
    return dict(**({"restores":agent.restores} if controller else {}),
                seed=seed, k=k, mode=mode, first=first, switches=switches,
                premature=premature, attempts=attempts, edits=edits, proofs=proofs,
                sha256=digest.hexdigest(), frozen=final)


def build(audit):
    graph = adjacency(9,audit)
    check_replay(cycles([0,0]+[p[0] for p in graph.values()],audit), [[2,3]], "initial cycle")
    original = receipts(audit)
    runs = []
    for start, study in ((0,"cycle-inference"), (100,"cycle-holdout")):
        baseline = {(r["seed"],r["k"]):r for r in source(study)["runs"] if r["mode"]=="phases"}
        for seed in range(start,start+16):
            rng = Random(seed)
            contexts = bytes(rng.choice(range(8)) if audit else rng.randrange(8) for _ in range(TRIALS))
            order = list(range(16))
            if start:
                Random(seed+20000).shuffle(order)
            feedback = [original[f] for f in order]
            for k in LEVELS:
                prior = baseline[seed,k]
                check_replay(prior.get("order",order), order, "paired task order")
                for mode in ("unknown","given"):
                    data = trial(graph,feedback,contexts,seed,k,mode,audit)
                    runs.append(dict(data,order=order,baseline=prior["first"]))
    return dict(protocol(STUDY),runs=runs)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"phase intersection across silent switches")
    return TRIALS*len(report["runs"])

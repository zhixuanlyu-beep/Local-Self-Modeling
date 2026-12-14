"""A local preference for retaining longer, still imperfect circuits."""

from random import Random

from .cycle_intersection import (Audit, Learner, LEVELS, TRIALS, adjacency, check_replay,
                                 protocol, receipts, source, trial)

STUDY = "cycle-rollback"


class LengthLearner(Learner):
    def __init__(self, graph, seed, clocks):
        super().__init__(graph, seed, clocks)
        self.preference = Random(seed+30000)
        self.steps = self.length = self.restores = 0
        self.saved = self.undo = None

    def step(self, bit):
        if bit:
            return super().step(bit)
        v = self.site
        old = self.rotor[v]
        reverting = self.undo is not None
        if reverting:
            if v != self.anchor or not self.permit:
                raise AssertionError("uncertified rollback")
            self.rotor[v] = self.undo
            self.undo = None
            self.permit = False
            self.restores += 1
        attempt, changed, proof = super().step(bit)
        if attempt:
            self.saved = (self.length, old)
            self.steps = 0
        self.steps += 1
        if self.site == self.anchor:
            self.length = self.steps
            self.steps = 0
            if proof and self.saved is not None:
                prior, port = self.saved
                if self.length < prior and self.preference.randrange(8):
                    self.undo = port
                self.saved = None
        return attempt, changed or reverting, proof


class LengthAudit(Audit):
    def __init__(self, graph, seed, clocks):
        super().__init__(graph, seed, clocks)
        self.random = Random(30000+seed)
        self.last_lap = ()
        self.backup = {}
        self.restore = False
        self.restores = 0

    def step(self, bit):
        if bit:
            return super().step(bit)
        v = self.site
        before = self.dest[v]
        if self.restore:
            check_replay([self.pending, self.path, list(self.backup)], [True, [], [v]], "undo site")
            self.dest[v] = self.backup.pop(v)[0]
            self.pending = self.restore = False
            self.restores += 1
        lap = tuple(self.path)+(v,)
        proposed, _, found = super().step(bit)
        if proposed:
            self.backup = {v:(before, len(self.last_lap))}
        if not self.path:
            check_replay(len(set(lap)), len(lap), "simple lap")
            self.last_lap = lap
            if found and self.backup:
                if self.backup[self.site][1] > len(lap):
                    self.restore = self.random.choice([False]+[True]*7)
                if not self.restore:
                    self.backup.clear()
        return proposed, before != self.site, found


def build(audit):
    prior = {(r["seed"],r["k"]):r for r in source("cycle-intersection")["runs"]
             if r["mode"]=="unknown"}
    graph = adjacency(9,audit)
    original = receipts(audit)
    runs = []
    for start in (0,100,200):
        for seed in range(start,start+16):
            rng = Random(seed)
            contexts = bytes(rng.choice(range(8)) if audit else rng.randrange(8) for _ in range(TRIALS))
            order = list(range(16))
            if start:
                Random(seed+20000).shuffle(order)
            feedback = [original[f] for f in order]
            for k in LEVELS:
                arm = trial(graph,feedback,contexts,seed,k,"rollback",audit,
                            LengthAudit if audit else LengthLearner)
                if start == 200:
                    control = trial(graph,feedback,contexts,seed,k,"unknown",audit)
                else:
                    control = prior[seed,k]
                    check_replay(control["order"],order,"paired order")
                runs.append(dict(order=order,arm=arm,control=control))
    return dict(protocol(STUDY),runs=runs)


def evidence():
    return build(False)


def verify(report):
    check_replay(report, build(True), "length-based reversible proposals")
    return (len(report["runs"])+64)*TRIALS

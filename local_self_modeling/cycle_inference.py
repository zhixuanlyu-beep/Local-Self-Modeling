"""Reject incompatible presentation delays using only query and success."""

from random import Random

from .cycle_memory import LEVELS, TRIALS, adjacency, check_replay, protocol, receipts, replay, run, source

STUDY = "cycle-inference"


class Observer:
    def __init__(self,mode):
        self.mode = mode
        self.time = self.streak = 0
        self.events = []
        self.live = list(LEVELS)
        if mode=="phases":
            self.phase = dict.fromkeys(LEVELS,0)
            self.left = {k:k for k in LEVELS}
            self.masks = {k:[0]*2048 for k in LEVELS}

    def __call__(self,word,bit):
        self.time += 1
        if self.mode=="length":
            self.streak = min(961,self.streak+1) if bit else 0
            if self.streak>15*self.live[0]:
                k = self.live.pop(0)
                self.events.append([self.time,k,word,"long"])
        else:
            for k in self.live[:]:
                addr = 2*word+bit
                self.masks[k][addr] |= 1<<self.phase[k]
                if self.masks[k][addr]==65535:
                    self.events.append([self.time,k,word,"success" if bit else "failure"])
                    self.live.remove(k)
                if not bit:
                    self.left[k] = k
                elif self.left[k]==1:
                    self.phase[k] = (self.phase[k]+1)%16
                    self.left[k] = k
                else:
                    self.left[k] -= 1
        return self.live[0]


class ReplayObserver:
    def __init__(self,mode):
        self.mode = mode
        self.time = self.last = 0
        self.events = []
        self.live = list(LEVELS)
        self.count = dict.fromkeys(LEVELS,0)
        self.seen = {}

    def __call__(self,word,bit):
        self.time += 1
        if not bit:
            self.last = self.time
        streak = self.time-self.last
        if self.mode=="length":
            for k in self.live[:]:
                if streak>=15*k+1:
                    self.events.append([self.time,k,word,"long"])
                    self.live.remove(k)
        else:
            for k in self.live[:]:
                key = k,word,bit
                if key not in self.seen:
                    self.seen[key] = set()
                self.seen[key].add(self.count[k]%16)
                if len(self.seen[key])==16:
                    self.events.append([self.time,k,word,("failure","success")[bit]])
                    self.live.remove(k)
                if streak and not streak%k:
                    self.count[k] += 1
        return min(self.live)


def build(audit):
    graph = adjacency(9,audit)
    feedback = receipts(audit)
    for v in graph:
        winners = [f for f in range(16) if feedback[f][v]==255]
        check_replay(len(winners),1,"each query has exactly one complete effect")
        check_replay(feedback[15-winners[0]][v],0,"complement impossible")
    baselines = {(r["k"],r["seed"],r["h"]):r for r in source("cycle-memory")["runs"]}
    rows = []
    for seed in range(16):
        rng = Random(seed)
        contexts = bytes(rng.choice(range(8)) if audit else rng.randrange(8) for _ in range(TRIALS))
        for k in LEVELS:
            for mode in ("length","phases"):
                observer = (ReplayObserver if audit else Observer)(mode)
                data = (replay if audit else run)(graph,feedback,contexts,seed,k,1,observer)
                check_replay(k in observer.live,True,"true delay retained")
                check_replay(data["later"],0,"stable coverage")
                check_replay(data["h"],min(observer.live),"safe minimum")
                controls = []
                for h in LEVELS:
                    r = baselines[k,seed,h]
                    controls.append([r["first"],r["losses"],r["switches"],r["premature"]])
                    if not observer.events and h==1:
                        check_replay({x:v for x,v in data.items() if x!="sha256"},
                                     {x:v for x,v in r.items() if x!="sha256"},"unchanged policy")
                rows.append(dict(data,mode=mode,events=observer.events,live=observer.live,controls=controls))
    return dict(protocol(STUDY),runs=rows)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"inferred delay safety")
    return TRIALS*len(report["runs"])

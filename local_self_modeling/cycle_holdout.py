"""Serial exclusion with bounded word-specific evidence on shuffled task orders."""

from random import Random

from .cycle_inference import Observer, ReplayObserver
from .cycle_memory import LEVELS, TRIALS, adjacency, check_replay, protocol, receipts, replay, run

STUDY = "cycle-holdout"


class Serial:
    def __init__(self,mode):
        self.mode = mode
        self.time = self.phase = self.count = 0
        self.h = 1
        self.anchor = None
        self.waiting = False
        self.events = []
        self.masks = {}

    def __call__(self,word,success):
        self.time += 1
        if self.h==64:
            return self.h
        if self.waiting:
            self.waiting = bool(success)
            return self.h
        if self.anchor is None:
            self.anchor = word
        if (word==self.anchor if self.mode=="anchor" else word<16):
            key = word,success
            self.masks[key] = self.masks.get(key,0) | (1<<self.phase)
            if self.masks[key]==65535:
                self.events.append([self.time,self.h,word,"success" if success else "failure"])
                self.h *= 4
                self.waiting = True
                self.masks.clear()
                self.phase = self.count = 0
                self.anchor = None
                return self.h
        self.count = self.count+1 if success else 0
        if self.count==self.h:
            self.phase = (self.phase+1)%16
            self.count = 0
        return self.h


class SerialAudit:
    def __init__(self,mode):
        self.mode = mode
        self.time = self.last = self.switches = 0
        self.index = 0
        self.active = True
        self.sites = set()
        self.events = []
        self.observed = set()

    def __call__(self,word,success):
        self.time += 1
        if self.index==3:
            return 64
        if not success:
            self.last = self.time
        if not self.active:
            self.active = not success
            return LEVELS[self.index]
        if not self.sites:
            self.sites = {word} if self.mode=="anchor" else set(range(2,16))
        k = LEVELS[self.index]
        if word in self.sites:
            key = (word,success,self.switches%16)
            if key not in self.observed:
                self.observed.add(key)
                if all((word,success,i) in self.observed for i in range(16)):
                    self.events.append([self.time,k,word,("failure","success")[success]])
                    self.observed.clear()
                    self.sites.clear()
                    self.index += 1
                    self.active = False
                    self.switches = 0
                    return LEVELS[self.index]
        if success and (self.time-self.last)%k==0:
            self.switches += 1
        return k


def build(audit):
    rows = []
    graph = adjacency(9,audit)
    original = receipts(audit)
    for seed in range(100,116):
        rng = Random(seed)
        contexts = bytes(rng.choice(range(8)) if audit else rng.randrange(8) for _ in range(TRIALS))
        order = list(range(16))
        Random(seed+20000).shuffle(order)
        feedback = [original[f] for f in order]
        for k in LEVELS:
            for mode in ("phases","anchor","prefix"):
                if mode=="phases":
                    observer = (ReplayObserver if audit else Observer)(mode)
                else:
                    observer = (SerialAudit if audit else Serial)(mode)
                data = (replay if audit else run)(graph,feedback,contexts,seed,k,1,observer)
                check_replay(data["h"]<=k,True,"safe lower bound")
                check_replay(all(e[1]!=k for e in observer.events),True,"true delay retained")
                check_replay(data["later"],0,"universal cycle preserved")
                rows.append(dict(data,mode=mode,events=observer.events,order=order))
    return dict(protocol(STUDY),runs=rows)


def evidence():
    return build(False)


def verify(report):
    check_replay(report,build(True),"serial hypothesis rejection on unseen task orders")
    return len(report["runs"])*TRIALS

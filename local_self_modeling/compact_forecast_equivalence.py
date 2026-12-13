"""Exact Boolean audit of the circuit prior to IC macro expansion."""

from functools import lru_cache
from hashlib import sha256

from .evidence import EvidenceError, check_replay
from .joint_emergence import protocol
from .native_compact_forecast import STATE, OLD, NEW, NOISE, PREDICTED, Predictor, labels

STUDY = "compact-forecast-equivalence"
ORDER = (*STATE,"enabled",*(x for pair in zip(OLD,NEW) for x in pair),*NOISE)
RESULTS = (*PREDICTED,"veto",*labels("after",4))


class Diagrams:
    def __init__(self):
        self.nodes = [(len(ORDER),i,i) for i in range(2)]
        self.unique = {}
        self.mux = lru_cache(None)(self._mux)

    def branch(self, position, low, high):
        if low==high:
            return low
        if position>=min(self.nodes[low][0],self.nodes[high][0]):
            raise EvidenceError("out-of-order Shannon branch")
        node = position,low,high
        key = self.unique.setdefault(node,len(self.nodes))
        if key==len(self.nodes):
            self.nodes.append(node)
        return key

    def _mux(self, s, a, b):
        if s<2 or a==b:
            return b if s else a
        args = s,a,b
        pos = min(self.nodes[i][0] for i in args)
        def restrict(bit):
            return self.mux(*(self.nodes[i][1+bit] if self.nodes[i][0]==pos else i for i in args))
        return self.branch(pos,restrict(0),restrict(1))

    def describe(self, root):
        reached = set()

        @lru_cache(None)
        def digest(i):
            if i<2:
                return bytes([i])
            reached.add(i)
            p,a,b = self.nodes[i]
            return sha256(bytes([p])+digest(a)+digest(b)).digest()
        fingerprint = digest(root).hex()
        return dict(nodes=len(reached),sha256=fingerprint,
                    support=sorted({ORDER[self.nodes[i][0]] for i in reached}))

    def mismatch(self, left, right):
        diff = self.mux(left,right,self.mux(right,1,0))

        @lru_cache(None)
        def count(i, pos):
            if i<2:
                return i<<(len(ORDER)-pos)
            p,a,b = self.nodes[i]
            return (count(a,p+1)+count(b,p+1))<<(p-pos)

        witness = None
        if diff:
            witness = [0]*len(ORDER)
            i = diff
            while i>=2:
                p,a,b = self.nodes[i]
                witness[p] = int(a==0)
                i = a or b
        return count(diff,0),witness


def lower(manager, circuit, outputs):
    values = {0:0,1:1}
    cones = {0:set(),1:set()}
    for i,name in enumerate(ORDER):
        values[name] = manager.branch(i,0,1)
        cones[name] = {name}
    for key,args in circuit.gates.items():
        values[key] = manager.mux(*(values[x] for x in args))
        cones[key] = set.union(*(cones[x] for x in args))
    return [(values[outputs[name]],sorted(cones[outputs[name]])) for name in RESULTS]


def audit_graph(circuit, outputs):
    from .compact_forecast_reference import roots
    manager = Diagrams()
    gate = lower(manager,circuit,outputs)
    expected = roots(manager)
    rows = []
    for name,(node,inputs),target in zip(RESULTS,gate,expected,strict=True):
        wrong,witness = manager.mismatch(node,target)
        rows.append(dict(name=name,inputs=inputs,actual=manager.describe(node),
                         reference=manager.describe(target),wrong=wrong,witness=witness,
                         premature=sorted(set(inputs)&set((*NEW,*NOISE))) if name in PREDICTED else []))
    return dict(protocol(STUDY), order=list(ORDER), assignments=1<<len(ORDER),
                gates=len(circuit.gates), outputs=rows)


def evidence():
    return audit_graph(*Predictor.graph())


def verify(report):
    from .compact_forecast_reference import verify_by_restriction
    check_replay(report,evidence(),"decision diagrams")
    verify_by_restriction()
    return 1<<len(ORDER)

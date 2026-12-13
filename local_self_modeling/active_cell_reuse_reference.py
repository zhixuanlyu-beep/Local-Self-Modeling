"""Scalar checks and independent classification by required tick and signature."""

from hashlib import sha256
from random import Random

from .active_cell_detours_reference import measure
from .active_cell_shadow_reference import history
from .active_cells_reference import change
from .evidence import EvidenceError, check_replay
from .joint_emergence import ROOT, protocol
from .validation import read_validation


def sources():
    for size in [19, 20]:
        for k in range(256):
            rng = Random(k)
            nodes = [[rng.choice(range(size+4)), rng.choice(range(size+4)), rng.choice(range(16))]
                     for _ in range(size)]
            yield "random", k, nodes, [rng.choice(range(size)) for _ in range(4)]
    for k in range(640):
        mixed, rest = divmod(k, 320)
        port, digits = divmod(rest, 64)
        addresses = list(range(5, 20)) + [20, 21, 22]*5
        nodes = [[addresses[2*i], addresses[2*i+1], 6] for i in range(15)]
        nodes[1][2] = 9 if mixed else 6
        nodes.append([20, 21, 6])
        for weight in (16, 4, 1):
            nodes.append([1, 0, (0, 1, 4, 5)[digits//weight%4]])
        yield "tree", k, nodes, [(0, 1, 16, 17, 18)[port], 18, 15, 0]
    groups = read_validation(ROOT / "results/active-cell-protection.json.gz")["groups"]
    for idx in (0, 5):
        for k, record in enumerate(groups[idx]["runs"]):
            yield "internal", k, record["cells"], record["outputs"]


def classify(width, count, inner, outer, f, delayed):
    spare = width-count-len(outer)
    if spare>=2:
        return "two-free"
    if spare==0:
        if count==16 and inner=={0} and len(outer)==3:
            if f==0:
                return "root"
            return "paired" if f==3 else "reuse-socket"
        return "unresolved"
    if f%2==0:
        return "direct"
    if 3 in outer:
        return "one-clock"
    if f not in inner:
        return "reuse-socket"
    if 0 in outer and delayed:
        return "delayed"
    if f==3 and {1, 2}<=outer:
        return "paired"
    return "unresolved"


def counts(nodes, ports):
    signatures = []
    for left, right, table in nodes:
        word = 0
        for pulse in (0, 1):
            values = [0, pulse]+[0]*(len(nodes)+2)
            word += (table//2**(2*values[left]+values[right])%2)<<pulse
        signatures.append(word)
    release = ports[2]
    ticks = [0]*len(nodes)
    pending = list(zip(ports, [1, 1, 2, 4 if signatures[release]==3 else 5]))
    while pending:
        node, t = pending.pop()
        if ticks[node]<t:
            ticks[node] = t
            pending.extend((x-4, t-1) for x in nodes[node][:2] if x>=4)
    core = [j for j in range(len(nodes)) if ticks[j]>=2]
    inner = {signatures[i] for i in core}
    outside = {s for s,t in zip(signatures, ticks) if t==1}-inner
    donor = next((i for i in core if signatures[i]==3), None)
    return len(core), inner, outside, signatures[ports[0]], donor is not None and donor!=release, signatures[release]


def branch(nodes, ports):
    return classify(len(nodes), *counts(nodes, ports)[:5])


def audit(source, record, branch=branch, minimum=19, allowance=60):
    kind, seed, nodes, ports = source
    n = len(nodes)
    mode = branch(nodes, ports)
    if measure(nodes, ports)[2]==65535:
        mode = "perfect"
    edits, switch = record["edits"], record["switch"]
    if not isinstance(edits, list) or len(edits)>8*n+allowance:
        raise EvidenceError("reuse length")
    if mode in ("unresolved", "perfect"):
        check_replay([edits, switch], [[], None], "unmodified start")
    elif type(switch) is not int or switch<0 or switch>=len(edits):
        raise EvidenceError("invalid reuse switch")
    digest = sha256()
    original = history(nodes, ports)
    protected = 0
    confirmation = blank = None
    for t in range(len(edits)+1):
        if t:
            ordinal = edits[t-1]
            if type(ordinal) is not int or ordinal not in range(n*(2*n+10)+4*(n-1)):
                raise EvidenceError("invalid reuse edit")
            nodes, ports = change(nodes, ports, ordinal)
        ready, gate, success = measure(nodes, ports)
        if protected & ~success:
            raise EvidenceError("lost protected task")
        protected = gate & success
        if switch is not None:
            if t<=switch:
                check_replay(history(nodes, ports), original, "behavior at switch")
            if t>=switch and blank is None:
                check_replay(gate, 0, "reuse silence")
            if t>switch and not any(ports) and all(not any(node) for node in nodes):
                blank = t
            if blank is not None and t<len(edits):
                check_replay(ready, 0, "blank assembly")
        for word in (ready, gate, success):
            digest.update(word.to_bytes(2, "little"))
        if success==65535:
            check_replay(t, len(edits), "first full score")
            confirmation = t
    if confirmation is None and (n>=minimum or mode!="unresolved"):
        raise EvidenceError("missing required path")
    check_replay(record, dict(kind=kind, seed=seed, size=n, branch=mode, edits=edits, switch=switch,
                              confirmation=confirmation, blank=blank, sha256=digest.hexdigest()), "reuse")


def verify(report):
    rows = report["witnesses"]
    check_replay(report, dict(protocol("active-cell-reuse"), witnesses=rows), "reuse protocol")
    check_replay(len(rows), 1664, "reuse matrix")
    for source, row in zip(sources(), rows, strict=True):
        audit(source, row)
    return len(rows)

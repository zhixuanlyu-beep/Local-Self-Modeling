"""All stability classes and mutation distances with a self-modifying gate."""

from collections import deque
from hashlib import sha256

from .joint_emergence import ROOT, pack, protocol
from .joint_emergence_reference import unpack
from .validation import read_validation

STUDY = "mutable-retention"
N = 1 << 18
BITS = tuple(1 << i for i in range(21))
UNREACHABLE = 255
TARGETS = {"successful": (1, 3), "imperfect": (2,), "reliable": (3,)}


def classes(source):
    success, silence = [unpack(source[key], N, ranks=True) for key in ("success", "silence")]
    status = bytearray(8 * N)
    gates = []
    for gate in range(8):
        good = bad = 0
        for word, (ok, missing) in enumerate(zip(success, silence)):
            observed = int(bool(ok)) + 2 * (ok + missing < 65535) + 4 * bool(missing)
            if observed & ~gate:
                continue
            if ok == 65535:
                status[gate * N + word] = 1
                good += 1
            else:
                status[gate * N + word] = 2
                bad += 1
        reliable = good == success.count(65535) and not bad
        if reliable:
            for word in range(gate * N, (gate + 1) * N):
                if status[word] == 1:
                    status[word] = 3
        gates.append(dict(gate=gate, good=good, bad=bad, reliable=reliable))
    return status, gates


def distances(status, targets):
    distance = bytearray([UNREACHABLE]) * len(status)
    queue = deque()
    for i, kind in enumerate(status):
        if kind in targets:
            queue.append(i)
            distance[i] = 0
    while queue:
        child = queue.popleft()
        for bit in BITS:
            parent = child ^ bit
            if not status[parent] and distance[parent] == UNREACHABLE:
                distance[parent] = distance[child] + 1
                queue.append(parent)
    path = None
    if distance[0] != UNREACHABLE:
        path = [0]
        while distance[path[-1]]:
            word = path[-1]
            path.append(next(word ^ b for b in BITS if distance[word ^ b] == distance[word] - 1))
    return dict(ranks=pack(distance), zero_path=path, reachable=len(status) - distance.count(UNREACHABLE))


def evidence():
    path = ROOT / "results" / "receipt-retention.json.gz"
    status, gates = classes(read_validation(path))
    return dict(protocol(STUDY), source_sha256=sha256(path.read_bytes()).hexdigest(),
                gates=gates, status=pack(status),
                regions={name: distances(status, targets) for name, targets in TARGETS.items()})

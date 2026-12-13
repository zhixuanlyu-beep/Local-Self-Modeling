"""Independently audit budgets, circuit responses and full pair stream digests."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_hold_reference import trial
from .active_cell_persistence import compile_walk
from .evidence import EvidenceError, check_replay
from .joint_emergence import protocol


def replay(job, *, stream=None):
    binary, n, arm, seed, limit, *reset = job
    data = BytesIO(check_output([binary, str(n), str(arm), str(seed), str(limit), *map(str,reset)]))
    epochs = []
    for drift in (0,1):
        events = data.read((20 if arm>=32 else 19 if arm>=25 else 18 if arm>=5 else 8)*limit)
        if stream is not None:
            stream.extend(events)
        digest = sha256(events).hexdigest()
        nodes = [list(data.read(3)) for _ in range(n)]
        wires = list(data.read(4))
        wins, early, issued, updates, veto, exempt, quiet, gate, h = map(int,data.readline().split())
        mask = sum(trial(nodes,wires,t,drift)[0]<<t for t in range(16))
        stable = mask==65535 and h and (gate//4)%4==2 and gate//16>=7
        if quiet and not stable:
            raise EvidenceError("idle pair without stable terminal state")
        epochs.append(dict(cells=nodes, outputs=wires, successes=wins, probes=64*limit-early,
                           timeouts=32*limit-issued, proposals=updates, vetoes=veto, bypasses=exempt,
                           idle=limit+1-quiet if quiet else None, gate=gate, latch=h, history=65280,
                           mask=mask, sha256=digest))
        if arm>=5:
            counts = list(map(int,data.readline().split()))
            epochs[-1].update(codes=counts[:16], rejected=counts[16:32],
                              accepted_loss=counts[32], false_veto=counts[33], exact=counts[34],
                              prefix=counts[35], clears=counts[36], strengths=counts[37:41])
            if arm>=11:
                epochs[-1]["updates"] = counts[41:]
    check_replay(data.read(), b"", "trailer")
    return dict(seed=seed, epochs=epochs)


def verify(report, release=False):
    rules = ("empty-table","empty-wide") if release else ("open","hard","leaky")
    study = "active-cell-release" if release else "active-cell-paired"
    groups = report["groups"]
    check_replay(report, dict(protocol(study),groups=groups), "preregistration")
    check_replay(len(groups),2*len(rules),"comparison arms")
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder, "active_paired_reference.cpp")
        for i, group in enumerate(groups):
            n = 5 if i<len(rules) else 8
            name = rules[i%len(rules)]
            arm = (3 if release else 0)+i%len(rules)
            jobs = [(binary,n,arm,seed,131072) for seed in range(32)]
            check_replay(group, dict(size=n, rule=name, runs=list(pool.map(replay,jobs))), name)
    return len(groups)*32*2*131072*32

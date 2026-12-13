"""Compare paired receipt policies with identical draws and task budgets."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from struct import unpack
from subprocess import check_output
from tempfile import TemporaryDirectory

from .active_cell_persistence import compile_walk
from .active_cells import acquire, deploy
from .joint_emergence import protocol


def simulate(job, *, stream=None):
    binary, n, policy, seed, pairs, *reset = job
    raw = check_output([binary, str(n), str(policy), str(seed), str(pairs), *map(str,reset)])
    epochs = []
    offset = 0
    for drift in range(2):
        end = offset+(20 if policy>=32 else 19 if policy>=25 else 18 if policy>=5 else 8)*pairs
        trace = raw[offset:end]
        if stream is not None:
            stream.extend(trace)
        nodes = [list(raw[i:i+3]) for i in range(end, end+3*n, 3)]
        ports = list(raw[end+3*n:end+3*n+4])
        offset = end+3*n+44
        results = unpack("<10I", raw[offset-40:offset])
        wins, probes, silent, changes, veto, bypass, last, code, latch, memory = results
        ready, frozen, _ = acquire(nodes, ports)
        mask = ready & (deploy(nodes, ports[3], frozen) ^ (65535*drift))
        epochs.append(dict(cells=nodes, outputs=ports, successes=wins, probes=probes,
                           timeouts=silent, proposals=changes, vetoes=veto, bypasses=bypass,
                           idle=last+1 if last<pairs else None, gate=code, latch=latch,
                           history=memory, mask=mask, sha256=sha256(trace).hexdigest()))
        if policy>=5:
            stats = unpack("<37I", raw[offset:offset+148])
            offset += 148
            end_levels = len(trace)-2-int(policy>=25)-int(policy>=32)
            epochs[-1].update(strengths=list(unpack("<4H",trace[end_levels-8:end_levels])),
                              codes=list(stats[:16]), rejected=list(stats[16:32]),
                              accepted_loss=stats[32], false_veto=stats[33], exact=stats[34],
                              prefix=stats[35], clears=stats[36])
        if policy>=11:
            epochs[-1]["updates"] = list(unpack("<4I",raw[offset:offset+16]))
            offset += 16
    return dict(seed=seed, epochs=epochs)


def evidence(release=False):
    arms = ((3,"empty-table"), (4,"empty-wide")) if release else (
        (0,"open"), (1,"hard"), (2,"leaky"))
    groups = []
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=4) as pool:
        binary = compile_walk(folder, "active_paired.cpp")
        for n in (5,8):
            for arm, name in arms:
                jobs = [(binary,n,arm,seed,131072) for seed in range(32)]
                groups.append(dict(size=n, rule=name, runs=list(pool.map(simulate,jobs))))
    return dict(protocol("active-cell-release" if release else "active-cell-paired"), groups=groups)

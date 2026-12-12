"""Reproduce every matched two-epoch hit without a stream switch."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .native_retention_budget import RECIPE
from .native_rule_reuse import execute
from .native_validation import modules
from .validation import read_validation

STUDY = "native-lifetime-paired"


def replay(job):
    upstream, revision, seed, order, epochs = job
    primitive, _, _, macros, fast = modules(upstream, revision,
                                            extra=("lafont_ic_macro_builder", "ic_fast_reducer"))
    run = execute(fast.FastNet, primitive.Net, macros, order, seed, 512,
                  recipe=RECIPE, inversion=[0] * 256 + [1] * 256)
    suffixes = []
    for phase, expected in enumerate(epochs):
        rows = run["rows"][256 * phase:256 * (phase + 1)]
        last = max((i for i, row in enumerate(rows, 1) if row[2][3]), default=0)
        check_replay([last, rows[-1][3]], expected, "stable entry and state")
        check_replay(all(row[2][1] for row in rows[last:]), True, "successful suffix")
        suffixes.append(256 - last)
    return dict(run, suffixes=suffixes)


def evidence(upstream):
    report = protocol(STUDY)
    path = ROOT / "results" / "native-lifetime.json.gz"
    report["source_sha256"] = sha256(path.read_bytes()).hexdigest()
    screen = read_validation(path)["screen"]["paired"]
    seeds = [i for i, pair in enumerate(screen) if all(e[0] is not None for e in pair)]
    jobs = [(upstream, report["plan"]["revision"], seed, order, screen[seed])
            for seed in seeds for order in ("fifo", "lifo")]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(replay, jobs))
    report["runs"] = [dict(seed=seed, orders=dict(fifo=results[2*i], lifo=results[2*i+1]))
                      for i, seed in enumerate(seeds)]
    return report


def verify(report, upstream):
    from .native_lifetime_reference import audit_paired
    audit_paired(report)
    check_replay(report, evidence(upstream), STUDY)
    return 512 * len(report["runs"])

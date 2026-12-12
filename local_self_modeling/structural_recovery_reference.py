"""Replay publication, expiration, local traversal and cost without the policy driver."""

from functools import lru_cache
from itertools import product

from .evidence import check_replay
from .formation_barriers import source_archive
from .joint_emergence import protocol
from .structural_recovery import independent, reference_search

TASKS = tuple(product(range(2), repeat=4))


def replay(base, schedule, policy):
    publications = []
    priority = ()
    epochs = []
    for law in schedule:
        @lru_cache(maxsize=4096)
        def measure(site):
            return sum(independent(base, site, law, task) for task in TASKS)

        incoming = publications[-1] if publications else None
        failed = None
        if incoming is not None:
            failed = next((i for i, task in enumerate(TASKS, 1)
                           if not independent(base, incoming, law, task)), None)
        diagnostic = 0 if incoming is None else failed or len(TASKS)
        cache = {}
        if incoming is not None and failed is None and policy != "reset":
            cache[incoming] = 16
        checks = []
        winner = None
        if policy == "recall":
            for site in reversed(publications):
                checks.append([site, measure(site), site in cache])
                cache[site] = measure(site)
                if cache[site] == 16:
                    winner = site
                    break
        reactivated = winner if winner != incoming else None
        journal = []
        if winner is None:
            origin = 0 if policy == "reset" or incoming is None else incoming
            winner, journal, benefits = reference_search(origin, measure, priority, cache)
            if policy == "retain_history" and benefits:
                priority = benefits
        if winner is not None:
            if winner in publications:
                publications.remove(winner)
            publications.append(winner)
            publications = publications[-3:] if policy == "recall" else [winner]
        paid = {site for site, _, cached in checks + journal if not cached}
        epochs.append(dict(law=law, first_bad_action=failed, detection_actions=diagnostic,
                           recovery_actions=len(paid) * 16, mismatches_before_withdrawal=int(bool(failed)),
                           formed=winner, reactivated=reactivated, cached_checks=checks,
                           attempts=journal, retained_count=len(publications)))
    return epochs


def verify(report, study):
    spec = protocol(study)
    joint, digest = source_archive()
    base = min(row["structure"] for row in joint["profiles"]["standard"]["winners"]) & ~4095
    runs = []
    for schedule in spec["plan"]["schedules"]:
        traces = {name: replay(base, schedule, name)
                  for name in ("reset", "retain", "retain_history", "recall")}
        savings = [a["recovery_actions"] - b["recovery_actions"]
                   for a, b in zip(traces["retain"], traces["recall"])]
        runs.append(dict(traces=traces, recall_actions_saved=savings))
    check_replay(report, dict(spec, joint_archive_sha256=digest, selector_base=base, runs=runs), study)
    return sum(len(schedule) * 4 for schedule in spec["plan"]["schedules"])

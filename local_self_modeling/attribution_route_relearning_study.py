"""Relearn and revoke one route repeatedly without resetting its lifetime error budget."""

from fractions import Fraction
from hashlib import sha256
from itertools import count
from math import isqrt, prod
from pathlib import Path

from .attribution_route_degradation_study import ROUTING, LikelihoodMonitor
from .attribution_sequential_routes_study import crossing_probabilities, fraction_pair, mixture_boundary, mixture_value
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "attribution-route-relearning.json"


def stage_allowance(lifetime_error, epoch):
    return lifetime_error / (2 * epoch * (epoch + 1))


class RouteLifecycle:
    """One explicit repair begins a new, protected learning episode."""

    def __init__(self, floor, degraded, lifetime_error):
        if floor.numerator != 1:
            raise ValueError("the exact upward mixture uses a reciprocal floor")
        if not 0 < degraded < floor < 1 or not 0 < lifetime_error < 1:
            raise ValueError("the route rates and lifetime budget must be interior probabilities in the declared order")
        self.floor = floor
        self.degraded = degraded
        self.lifetime_error = lifetime_error
        self.epoch = 0
        self.phase = "awaiting_repair"
        self.trials = self.hits = 0
        self.monitor = None

    @property
    def usable(self):
        return self.phase == "certified"

    def open_repair(self):
        self.epoch += 1
        self.phase = "learning"
        self.trials = self.hits = 0
        self.monitor = None

    def observe(self, hit):
        if self.phase == "learning":
            self.trials += 1
            self.hits += int(hit)
            alpha = stage_allowance(self.lifetime_error, self.epoch)
            if alpha * mixture_value(self.trials, self.hits, self.floor.denominator) >= 1:
                self.phase = "certified"
                self.monitor = LikelihoodMonitor(self.floor, self.degraded, alpha)
        elif self.usable and self.monitor.observe(hit):
            self.phase = "withdrawn"
        return self.phase


def deterministic_delays(epochs, floor, degraded, lifetime_error):
    rows = []
    for epoch in epochs:
        learner = RouteLifecycle(floor, degraded, lifetime_error)
        learner.epoch = epoch - 1
        learner.open_repair()
        for trials in count(1):
            if learner.observe(True) == "certified":
                break
        alpha = stage_allowance(lifetime_error, epoch)
        check_replay(alpha * mixture_value(trials - 1, trials - 1, floor.denominator) < 1, True,
                     "even all successes cannot publish earlier")
        for delay in count(1):
            if learner.observe(False) == "withdrawn":
                break
        check_replay(learner.monitor.revoked_at, delay, "withdrawal never reuses a certification trial")
        rows.append({"epoch": epoch, "stage_allowance": fraction_pair(alpha), "all_success_publication": trials,
                     "all_failure_withdrawal": delay})
    return rows


def fixed_window(window, floor, lifetime_error):
    most_evidence = mixture_value(window, window, floor.denominator)
    available = lifetime_error * most_evidence / 2
    limit = (isqrt(1 + 4 * (available.numerator // available.denominator)) - 1) // 2
    if limit:
        check_replay(stage_allowance(lifetime_error, limit) * most_evidence >= 1, True, "the last viable all-success epoch can publish")
    check_replay(stage_allowance(lifetime_error, limit + 1) * most_evidence < 1, True,
                 "all later epochs exhaust the fixed stable window")
    return {"stable_trials": window, "last_viable_epoch": limit, "first_impossible_epoch": limit + 1}


def null_attempt_error(window, floor, alpha):
    thresholds = [mixture_boundary(n, floor.denominator, 1 / alpha) for n in range(1, window + 1)]
    return crossing_probabilities(thresholds, fraction_pair(floor))[-1]


def repeated_failed_repairs(attempts, window, floor, lifetime_error):
    first = stage_allowance(lifetime_error, 1)
    reused_once = null_attempt_error(window, floor, first)
    reused = 1 - (1 - reused_once) ** attempts
    per_epoch = [null_attempt_error(window, floor, stage_allowance(lifetime_error, epoch))
                 for epoch in range(1, attempts + 1)]
    reserved = sum(stage_allowance(lifetime_error, epoch) for epoch in range(1, attempts + 1))
    check_replay(reserved, lifetime_error * attempts / (2 * (attempts + 1)), "finite telescoping allocation leaves future risk budget")
    for epoch, error in enumerate(per_epoch, start=1):
        check_replay(error <= stage_allowance(lifetime_error, epoch), True, "each restart has its own error bound")
    allocated = 1 - prod(1 - error for error in per_epoch)
    check_replay(reused > lifetime_error and allocated <= lifetime_error / 2, True,
                 "fresh data alone do not justify reusing the same inferential budget")
    check_replay(reused_once > 0, True, "unlimited independent attempts with the same positive chance eventually fail")
    return {"attempts": attempts, "stable_trials_per_attempt": window, "boundary_law": fraction_pair(floor),
            "reused_single_attempt_error": fraction_pair(reused_once), "reused_ever_error": fraction_pair(reused),
            "allocated_ever_error": fraction_pair(allocated), "spent_publication_allowance": fraction_pair(reserved)}


def physical_repairs(sequence, edge, window, floor, degraded, lifetime_error):
    origin, command, target = edge
    success, failure = (origin, target, 2, origin), (origin, origin)
    for path in (success, failure):
        check_replay(all(after in ROUTING[before][command] for before, after in zip(path, path[1:])), True,
                     "every monitored hit or miss is an admitted physical route walk")
    learner = RouteLifecycle(floor, degraded, lifetime_error)
    rows = []
    for repair in sequence:
        learner.open_repair()
        check_replay((learner.usable, learner.trials, learner.hits), (False, 0, 0), "the observed repair boundary suspends old knowledge")
        trace = EvidenceDigest()
        if repair == "failed":
            for _ in range(window):
                phase = learner.observe(failure[1] == target)
                check_replay(phase, "learning", "an ineffective repair cannot publish on this failed trace")
                trace.record([failure, phase])
            rows.append({"epoch": learner.epoch, "repair": repair, "trials": window, "result": "abstain", "trace": trace.summary()})
            continue

        check_replay(repair, "restored", "the preregistered repair regime is explicit")
        for first in count(1):
            phase = learner.observe(success[1] == target)
            trace.record([success, phase])
            if phase == "certified":
                break
        for last in count(1):
            phase = learner.observe(failure[1] == target)
            trace.record([failure, phase])
            if phase == "withdrawn":
                break
        check_replay(learner.usable, False, "the previously reusable route is suspended after its new failure")
        rows.append({"epoch": learner.epoch, "repair": repair, "fresh_trials_to_publication": first,
                     "fresh_failures_to_withdrawal": last, "result": phase, "trace": trace.summary()})
    return {"edge": edge, "epochs": rows}


def evidence(degradation_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(degradation_path, plan["attribution_route_degradation_sha256"])
    check_replay(source["study"], "attribution-route-degradation", "pinned partial-degradation monitor")
    floor, lifetime = Fraction(*source["floor"]), Fraction(*source["per_edge_false_alarm"])
    case = next(row for row in source["cases"] if row["alternative"] == [1, 6])
    degraded = Fraction(*case["alternative"])
    return {"study": "attribution-route-relearning", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "floor": fraction_pair(floor), "per_route_lifetime_error": fraction_pair(lifetime),
            "delay": deterministic_delays(plan["epochs"], floor, degraded, lifetime),
            "fixed_window": fixed_window(plan["finite_repair_window"], floor, lifetime),
            "failed_repairs": repeated_failed_repairs(plan["failed_repair_attempts"], plan["failed_repair_window"], floor, lifetime),
            "physical": physical_repairs(plan["physical_repair_sequence"], tuple(case["physical"]["edge"]),
                                         plan["failed_repair_window"], floor, degraded, lifetime)}


def verify_attribution_route_relearning(stored, degradation_path):
    expected = read_json(canonical_json(evidence(degradation_path)))
    check_replay(stored, expected, "repeated route publication and withdrawal under a shared lifetime budget")
    return len(expected["physical"]["epochs"])

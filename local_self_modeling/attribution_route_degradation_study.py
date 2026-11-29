"""Detect a persistent nonzero decrease in the rate of a learned route."""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import count, product
from pathlib import Path

from .attribution_route_revocation_study import FailureMonitor, allocation_weight
from .attribution_sequential_routes_study import fraction_pair
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "attribution-route-degradation.json"
ROUTING = (((0, 1), (0,)), ((2,), (1,)), ((0,), (2,)))


@dataclass
class LikelihoodMonitor:
    floor: Fraction
    alternative: Fraction
    alpha: Fraction
    trials: int = 0
    started: Fraction = Fraction(0)
    unstarted: Fraction = Fraction(1)
    revoked_at: int | None = None

    @property
    def evidence(self):
        return self.started + self.unstarted

    def observe(self, hit):
        if self.revoked_at is not None:
            return True
        weight = allocation_weight("dyadic", self.trials)
        multiplier = self.alternative / self.floor if hit else (1 - self.alternative) / (1 - self.floor)
        self.started = (self.started + weight) * multiplier
        self.unstarted -= weight
        self.trials += 1
        if self.evidence * self.alpha >= 1:
            self.revoked_at = self.trials
        return self.revoked_at is not None


def likelihood(trials, hits, floor, alternative):
    return (alternative / floor) ** hits * ((1 - alternative) / (1 - floor)) ** (trials - hits)


def cutoff(trials, floor, alternative, alpha_at_change):
    """Largest number of hits still sufficient at this endpoint."""
    low, high = -1, trials + 1
    while high - low > 1:
        middle = (low + high) // 2
        if alpha_at_change * likelihood(trials, middle, floor, alternative) >= 1:
            low = middle
        else:
            high = middle
    return low


def binomial_cdf(trials, hits, law):
    success, denominator = law.numerator, law.denominator
    if hits < 0:
        return Fraction(0)
    if hits >= trials:
        return Fraction(1)
    failure = denominator - success
    mass = term = failure ** trials
    for k in range(hits):
        term = term * (trials - k) * success // ((k + 1) * failure)
        mass += term
    return Fraction(mass, denominator ** trials)


def endpoint(trials, age, floor, alternative, alpha):
    spend = alpha * allocation_weight("dyadic", age)
    greatest = cutoff(trials, floor, alternative, spend)
    return {"trials": trials, "maximum_hits": greatest,
            "guaranteed_detection_probability": fraction_pair(binomial_cdf(trials, greatest, alternative))}


def checked_budget(age, floor, alternative, alpha, target):
    trials = 1
    previous = None
    while True:
        row = endpoint(trials, age, floor, alternative, alpha)
        if Fraction(*row["guaranteed_detection_probability"]) >= target:
            return {"change_age": age, "checked_budget": row, "previous_doubling_budget": previous}
        previous = row
        trials *= 2


def kl_base(rate, reference):
    """The exponential of Bernoulli relative entropy times the rate denominator."""
    return (rate / reference) ** rate.numerator * ((1 - rate) / (1 - reference)) ** (rate.denominator - rate.numerator)


def information_lower_bound(floor, alternative, target, allowed_null):
    """Solve the KL data-processing inequality with rational powers, without logarithms."""
    unit = kl_base(alternative, floor) ** target.denominator
    required = kl_base(target, allowed_null) ** alternative.denominator
    low, high = 0, 1
    while unit ** high < required:
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        if unit ** middle >= required:
            high = middle
        else:
            low = middle
    return high


def exact_checks(floor, alternative, alpha):
    digest = EvidenceDigest()
    for word in product((0, 1), repeat=8):
        monitor = LikelihoodMonitor(floor, alternative, alpha)
        for end, hit in enumerate(word, start=1):
            check_replay(monitor.observe(hit), False, "the preregistered budget cannot cross on these short histories")
            expected = sum(allocation_weight("dyadic", start) * (likelihood(end - start, sum(word[start:end]), floor, alternative) - 1)
                           for start in range(end)) + 1
            check_replay(monitor.evidence, expected, "one recursion equals an explicit mixture of all started and future tests")
            digest.record([word[:end], fraction_pair(expected)])
    for trials in range(9):
        for hits in range(-1, trials + 1):
            literal = sum(alternative ** count_hits * (1 - alternative) ** (trials - count_hits)
                          for word in product((0, 1), repeat=trials) if (count_hits := sum(word)) <= hits)
            check_replay(binomial_cdf(trials, hits, alternative), Fraction(literal), "literal histories verify endpoint probability")
    mean_factor = floor * alternative / floor + (1 - floor) * (1 - alternative) / (1 - floor)
    check_replay(mean_factor, Fraction(1), "the multiplier at the healthy boundary preserves expected evidence")
    return digest.summary()


def failure_run_limit(floor, alpha):
    partial = Fraction(1, 4)
    check_replay((1 - partial) ** 3 <= (1 - floor) ** 2, True, "power comparison for the prior failure-run rule")
    ever_alarm = Fraction(11, 100)
    check_replay(64 * alpha ** 2 < ever_alarm ** 3, True, "four times the two-thirds power of alpha is below eleven percent")
    return {"alternative": fraction_pair(partial), "prior_allocation": "telescoping",
            "ever_detects_upper_bound": fraction_pair(ever_alarm), "misses_forever_lower_bound": fraction_pair(1 - ever_alarm)}


def physical_replay(edge, age, floor, alternative, alpha):
    origin, command, target = edge
    reached = (origin, target, 2, origin)
    missed = (origin, origin)
    for path in (reached, missed):
        check_replay(all(b in ROUTING[a][command] for a, b in zip(path, path[1:])), True, "these are allowed physical route outcomes")
    likelihood_monitor = LikelihoodMonitor(floor, alternative, alpha)
    run_monitor = FailureMonitor("telescoping", floor.denominator, alpha)
    for _ in range(age):
        likelihood_monitor.observe(True)
        run_monitor.observe(True)
    trace, successes = EvidenceDigest(), 0
    for trial in count(1):
        hit = (trial - 1) % alternative.denominator >= alternative.denominator - alternative.numerator
        path = reached if hit else missed
        actual = path[1] == target
        successes += actual
        check_replay(run_monitor.observe(actual), False, "the old failure-run rule sees no long enough zero-hit streak")
        alarm = likelihood_monitor.observe(actual)
        trace.record([trial, path, alarm])
        if alarm:
            break
    check_replay(successes > 0, True, "degraded route still executes successfully before withdrawal")
    return {"edge": edge, "change_age": age, "post_change_replay": trace.summary(),
            "successful_transitions_before_withdrawal": successes, "prior_monitor_revoked": False,
            "likelihood_revoked_at": likelihood_monitor.revoked_at}


def evidence(revocation_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(revocation_path, plan["attribution_route_revocation_sha256"])
    check_replay(source["study"], "attribution-route-revocation", "pinned extinction monitor")
    floor, alpha = Fraction(*plan["floor"]), Fraction(*source["per_edge_false_alarm"])
    target, blocks = Fraction(*plan["detection_probability"]), plan["lower_bound_blocks"]
    histories, cases = plan["change_ages"], []
    for label in plan["degraded_probabilities"]:
        alternative = Fraction(*label)
        budgets = [checked_budget(age, floor, alternative, alpha, target) for age in histories]
        lower = information_lower_bound(floor, alternative, target, alpha)
        check_replay(budgets[0]["checked_budget"]["trials"] >= lower, True, "the certified budget is consistent with the information lower bound")
        cases.append({"alternative": label, "checked_budgets": budgets, "immediate_change_lower_bound": lower,
                      "some_window_lower_bound": information_lower_bound(floor, alternative, target, alpha / (blocks * (1 - alpha))),
                      "exact_checks": exact_checks(floor, alternative, alpha),
                      "physical": physical_replay(tuple(source["physical_control"]["withdrawn_edge"]), histories[1], floor, alternative, alpha)})
    return {"study": "attribution-route-degradation", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "floor": fraction_pair(floor), "per_edge_false_alarm": fraction_pair(alpha),
            "detection_probability": fraction_pair(target), "lower_bound_blocks": blocks,
            "cases": cases, "previous_monitor_limit": failure_run_limit(floor, alpha)}


def verify_attribution_route_degradation(stored, revocation_path):
    expected = read_json(canonical_json(evidence(revocation_path)))
    check_replay(stored, expected, "partial degradation and exact anytime monitoring evidence")
    return len(expected["cases"])

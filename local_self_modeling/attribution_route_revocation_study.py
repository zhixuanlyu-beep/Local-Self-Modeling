"""Monitor a certified route for permanent loss with a lifetime false-alarm budget."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .attribution_calibration_study import SAFE, classify
from .attribution_coverage_study import MOVES
from .attribution_live_coverage_study import reachable
from .attribution_sequential_routes_study import fraction_pair
from .attribution_uncertain_coverage_study import survey_path
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "attribution-route-revocation.json"
ALLOCATIONS = ("telescoping", "dyadic")


def allocation_weight(name, age):
    if name == "telescoping":
        return Fraction(1, (age + 1) * (age + 2))
    if name == "dyadic":
        epoch = (age + 1).bit_length() - 1
        return Fraction(1, (1 << epoch) * (epoch + 1) * (epoch + 2))
    raise ValueError(f"unknown error allocation: {name}")


def failure_delays(name, denominator, alpha, maximum_age):
    failure = Fraction(denominator - 1, denominator)
    delay, tail = 0, Fraction(1)
    delays = []
    for age in range(maximum_age + 1):
        assigned = alpha * allocation_weight(name, age)
        while tail > assigned:
            delay += 1
            tail *= failure
        check_replay(tail <= assigned < tail / failure, True, "the failure threshold is exactly minimal")
        delays.append(delay)
    return delays


@dataclass
class FailureMonitor:
    allocation: str
    denominator: int
    alpha: Fraction
    trials: int = 0
    after_last_hit: int = 0
    revoked_at: int | None = None

    def observe(self, hit):
        if self.revoked_at is not None:
            return True
        self.trials += 1
        if hit:
            self.after_last_hit = self.trials
        else:
            duration = self.trials - self.after_last_hit
            probability = Fraction(self.denominator - 1, self.denominator) ** duration
            if probability <= self.alpha * allocation_weight(self.allocation, self.after_last_hit):
                self.revoked_at = self.trials
        return self.revoked_at is not None


def run_probabilities(delays, denominator, horizon):
    healthy_miss_weight = denominator - 1
    live, alarms, total = {0: 1}, 0, 1
    probabilities = [Fraction(0)]
    for time in range(1, horizon + 1):
        next_live = {time: sum(live.values())}
        alarms *= denominator
        total *= denominator
        for start, previous in live.items():
            weight = previous * healthy_miss_weight
            if time - start >= delays[start]:
                alarms += weight
            else:
                next_live[start] = weight
        check_replay(sum(next_live.values()) + alarms, total, "the physical failure-run process conserves probability")
        probabilities.append(Fraction(alarms, total))
        live = next_live
    return probabilities


def last_hit_probabilities(delays, denominator, horizon):
    """Independently schedule first alarms by a surviving success followed by a full run."""
    failure = denominator - 1
    alarms_at = defaultdict(int, {delays[0]: failure ** delays[0]})
    alarms, total = 0, 1
    probabilities = [Fraction(0)]
    for time in range(1, horizon + 1):
        due = time + delays[time]
        if due <= horizon:
            alarms_at[due] += (total - alarms) * failure ** delays[time]
        alarms = alarms * denominator + alarms_at[time]
        total *= denominator
        probabilities.append(Fraction(alarms, total))
    return probabilities


def monitor_evidence(name, denominator, alpha, ages, horizons):
    delays = failure_delays(name, denominator, alpha, max(*ages, *horizons))
    healthy = run_probabilities(delays, denominator, max(horizons))
    check_replay(healthy, last_hit_probabilities(delays, denominator, max(horizons)), "independent exact first-alarm laws")
    check_replay(healthy[-1] <= alpha, True, "finite-prefix false alarms stay below the lifetime allocation")
    sharp = []
    for age in ages:
        monitor = FailureMonitor(name, denominator, alpha)
        for _ in range(age):
            monitor.observe(True)
        for _ in range(delays[age] - 1):
            check_replay(monitor.observe(False), False, "an all-success prefix delays revocation until the sharp bound")
        check_replay(monitor.observe(False), True, "revocation occurs on the exact final qualifying trial")
        check_replay(monitor.revoked_at, age + delays[age], "the post-change horizon is tight")
        sharp.append({"change_age": age, "delay": delays[age], "allocation": fraction_pair(alpha * allocation_weight(name, age))})
    return {"allocation": name, "sharp_delays": sharp,
            "healthy": [{"trials": h, "first_alarm_by": fraction_pair(healthy[h])} for h in horizons]}


def fixed_delay_comparison(denominator, delay, blocks):
    failure_word = Fraction(denominator - 1, denominator) ** delay
    risk = 1 - (1 - failure_word) ** blocks
    # Requires only a bound on detection conditional on still monitoring, averaged across prior histories.
    mass = blocks * failure_word
    weaker_risk = mass / (1 + mass)
    return {"delay": delay, "blocks": blocks, "healthy_failure_word": fraction_pair(failure_word),
            "minimum_false_alarm_with_uniform_conditional_guarantee": fraction_pair(risk),
            "minimum_lifetime_error_with_averaged_guarantee": fraction_pair(weaker_risk)}


def physical_control(source, denominator, alpha, age):
    baseline = source["learned_certificate"]
    edges = next(row["edges"] for row in baseline["published"] if row["floor"] == [1, denominator])
    by_source = {origin: target for origin, command, target in edges if command == 0}
    catalogue = set(by_source)
    entry = baseline["history"][-1]
    expected = by_source[entry]
    delays = failure_delays("dyadic", denominator, alpha, age)
    monitor = FailureMonitor("dyadic", denominator, alpha)
    historical = EvidenceDigest()
    for _ in range(age):
        path = [entry, expected]
        while path[-1] != entry:
            path.append(by_source[path[-1]])
        check_replay(set(path), catalogue, "each healthy qualified attempt really returns the certified successor")
        check_replay(monitor.observe(path[1] == expected), False, "the old certificate stays live on the healthy trace")
        historical.record(path)

    stalled = tuple(tuple((mode if mode == entry or command == 1 else by_source[mode],) for command in MOVES)
                    for mode in sorted(catalogue))
    commands = (0,) * (len(catalogue) - 1)
    path = [entry]
    for command in commands:
        path.append(stalled[path[-1]][command][0])
    faulty = tuple(tuple(row) for row in baseline["hidden_fault"])
    records, samples, _ = survey_path(stalled, faulty, commands, path, "00")
    check_replay(classify(records), SAFE, "the unchanged timed receipt rule can be fooled before revocation")
    pending_coverage = set(path) != catalogue
    check_replay(pending_coverage, True, "the independent complete-coverage gate still abstains")

    early = len(commands)
    current = entry
    actual = EvidenceDigest()
    for attempt in range(1, delays[age] + 1):
        after = stalled[current][0][0]
        revoked = monitor.observe(after == expected)
        if attempt == early:
            check_replay(revoked, False, "the unresolved observation can occur before the monitor reacts")
        if attempt < delays[age]:
            check_replay(revoked, False, "the prior route is still considered live before the threshold")
        actual.record([attempt, current, after, revoked])
        current = after
    check_replay(monitor.revoked_at, age + delays[age], "the extinct physical route is withdrawn on time")
    remaining = tuple(tuple(target for origin, command, target in edges if origin == mode and (origin, command, target) != (entry, 0, expected))
                      for mode in sorted(catalogue))
    check_replay(reachable(remaining, entry), {entry}, "withdrawing this edge invalidates the previous coverage certificate")
    return {"healthy_monitoring": historical.summary(), "failure_replay": actual.summary(),
            "withdrawn_edge": (entry, 0, expected), "delay": delays[age], "change_age": age,
            "before_alarm_calibration": {"samples": samples, "timed_gate": SAFE, "coverage_gate": "abstain"}}


def evidence(sequential_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(sequential_path, plan["attribution_sequential_routes_sha256"])
    check_replay(source["study"], "attribution-sequential-routes", "pinned publication and drift control")
    denominator_values = [d for n, d in plan["floors"] if n == 1]
    check_replay(len(denominator_values), len(plan["floors"]), "integer scaling for each monitored floor")
    family = Fraction(*plan["family_false_alarm"])
    alpha = family / plan["monitored_edges"]
    floors = [{"floor": (1, d), "monitors": [monitor_evidence(name, d, alpha, plan["change_ages"], plan["healthy_horizons"])
                for name in ALLOCATIONS], "fixed_deadline": fixed_delay_comparison(d, plan["comparison_delay"], plan["comparison_blocks"])}
              for d in denominator_values]
    return {"study": "attribution-route-revocation", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "family_false_alarm": fraction_pair(family), "per_edge_false_alarm": fraction_pair(alpha), "floors": floors,
            "physical_control": physical_control(source, denominator_values[0], alpha, plan["change_ages"][2])}


def verify_attribution_route_revocation(stored, sequential_path):
    expected = read_json(canonical_json(evidence(sequential_path)))
    check_replay(stored, expected, "route drift revocation and lifetime false alarm")
    return len(expected["floors"])

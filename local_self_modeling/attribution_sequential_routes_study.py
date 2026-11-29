"""Certify persistent route probabilities with an anytime-valid mixture test."""

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import comb
from pathlib import Path

from .attribution_blind_coverage_study import CLEAN, output_row
from .attribution_calibration_study import SAFE, UNSAFE, classify
from .attribution_certified_routing_study import certificate_from_trace
from .attribution_coverage_study import MOVES
from .attribution_live_coverage_study import reachable, walk
from .attribution_uncertain_coverage_study import survey_path
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "attribution-sequential-routes.json"


def fraction_pair(value):
    return value.numerator, value.denominator


def mixture_value(trials, hits, denominator):
    """Integrate the likelihood ratio uniformly over alternatives above 1/denominator."""
    multiplier = denominator - 1
    term = multiplier ** hits
    numerator = term
    for j in range(hits):
        term = term * (trials + 1 - j) // ((j + 1) * multiplier)
        numerator += term
    return Fraction(numerator, (trials + 1) * comb(trials, hits))


def polynomial_integral(trials, hits, denominator):
    floor = Fraction(1, denominator)
    misses = trials - hits
    upper = 1 - floor
    integral = sum((-1) ** j * comb(hits, j) * upper ** (misses + j + 1) / (misses + j + 1) for j in range(hits + 1))
    return integral / (upper * floor ** hits * upper ** misses)


@lru_cache(maxsize=None)
def mixture_boundary(trials, denominator, threshold):
    """The mixture is nondecreasing in hits for a fixed number of trials."""
    low, high = -1, trials + 1
    while high - low > 1:
        middle = (low + high) // 2
        if mixture_value(trials, middle, denominator) >= threshold:
            high = middle
        else:
            low = middle
    return high


def fixed_boundary(trials, denominator, threshold):
    """Smallest hit count with a fixed-time exact binomial tail at most 1/threshold."""
    scale = denominator ** trials
    tail, term, boundary = 0, 1, trials + 1
    for hits in range(trials, -1, -1):
        tail += term
        if tail * threshold > scale:
            break
        boundary = hits
        term = term * hits * (denominator - 1) // (trials - hits + 1)
    return boundary


def crossing_probabilities(boundaries, law):
    """Propagate integer mass that has not crossed, plus absorbed first-crossing mass."""
    hits_weight, scale = law
    misses_weight = scale - hits_weight
    surviving, crossed, mass = [1], 0, 1
    probabilities = [Fraction(0)]
    for trials, boundary in enumerate(boundaries, start=1):
        after = [0] * (trials + 1)
        crossed *= scale
        mass *= scale
        for hits, weight in enumerate(surviving):
            after[hits] += weight * misses_weight
            after[hits + 1] += weight * hits_weight
        crossed += sum(after[boundary:])
        surviving = after[:boundary]
        check_replay(crossed + sum(surviving), mass, "first-crossing and survival mass are exact")
        probabilities.append(Fraction(crossed, mass))
    return probabilities


def exhaustive_small_checks(denominator, threshold):
    digest = EvidenceDigest()
    floor = Fraction(1, denominator)
    for trials in range(9):
        for hits in range(trials + 1):
            value = mixture_value(trials, hits, denominator)
            check_replay(value, polynomial_integral(trials, hits, denominator), "independent exact integration")
            update = floor * mixture_value(trials + 1, hits + 1, denominator) + (1 - floor) * mixture_value(trials + 1, hits, denominator)
            check_replay(update, value, "at the boundary null the mixture is a martingale")
            digest.record([trials, hits, fraction_pair(value)])

    for boundary in (mixture_boundary, fixed_boundary):
        cuts = [boundary(trials, denominator, threshold) for trials in range(1, 9)]
        for law in ((1, denominator), (1, 2)):
            a, b = law
            absorbed = 0
            for word in product((0, 1), repeat=len(cuts)):
                if any(sum(word[:i]) >= cut for i, cut in enumerate(cuts, start=1)):
                    absorbed += a ** sum(word) * (b - a) ** (len(word) - sum(word))
            check_replay(crossing_probabilities(cuts, law)[-1], Fraction(absorbed, b ** len(cuts)),
                         "independent literal observation words attain the same crossing probability")
    return digest.summary()


def trial_power(plan, denominator, threshold):
    horizons = plan["horizons"]
    maximum = max(horizons)
    anytime = [mixture_boundary(trials, denominator, threshold) for trials in range(1, maximum + 1)]
    fixed = [fixed_boundary(trials, denominator, threshold) for trials in range(1, maximum + 1)]
    laws = []
    for law in plan["laws"]:
        probability = Fraction(*law)
        if probability < Fraction(1, denominator):
            continue
        optional = crossing_probabilities(anytime, law)
        repeatedly_fixed = crossing_probabilities(fixed, law)
        if probability == Fraction(1, denominator):
            check_replay(optional[-1] <= Fraction(1, 1) / threshold, True, "optional inspection respects the per-test error")
            check_replay(repeatedly_fixed[-1] > Fraction(1, 1) / threshold, True, "reusing fixed-time tests exceeds the nominal level")
        laws.append({"law": law, "horizons": [{"trials": t, "mixture": fraction_pair(optional[t]),
                     "repeated_fixed": fraction_pair(repeatedly_fixed[t])} for t in horizons],
                     "median_mixture_trials": next((t for t, value in enumerate(optional) if value >= Fraction(1, 2)), None)})
    return {"floor": (1, denominator), "small_exact_checks": exhaustive_small_checks(denominator, threshold), "laws": laws}


def learned_routes(routing, denominators, threshold):
    size = len(routing)
    row_counts, edge_counts = Counter(), Counter()
    certificates = {denominator: set() for denominator in denominators}
    discoveries, trace = {}, [0]
    for tick in range(1, 1_001):
        before = trace[-1]
        command = 0
        after = routing[before][command]
        trace.append(after)
        row_counts[before, command] += 1
        edge_counts[before, command, after] += 1
        trials = row_counts[before, command]
        for denominator, certified in certificates.items():
            for target in range(size):
                key = (before, command, target)
                if target != before and mixture_value(trials, edge_counts[key], denominator) >= threshold:
                    certified.add(key)
            graph = tuple(tuple(sorted({target for origin, _, target in certified if origin == mode})) for mode in range(size))
            if denominator not in discoveries and all(len(reachable(graph, mode)) == size for mode in range(size)):
                discoveries[denominator] = {"moves": tick, "edges": sorted(certified)}
        if len(discoveries) == len(certificates):
            break
    check_replay(len(discoveries), len(certificates), "an observed cycle supplies a strongly connected certificate")
    return trace, discoveries


def continuation_control(routing, denominators, threshold):
    size = len(routing)
    trace, publications = learned_routes(routing, denominators, threshold)
    # Route learning receives only selected commands and selector labels, not body calibration receipts.
    historical = certificate_from_trace(size, (0,) * (len(trace) - 1), trace)
    witnessed = {(i, j, target) for i, row in enumerate(historical) for j, targets in enumerate(row) for target in targets}
    check_replay(all(set(published["edges"]) <= witnessed for published in publications.values()), True,
                 "published edges were actually observed")
    entry = trace[-1]
    withheld = routing[entry][0]
    changed = tuple((mode,) * len(MOVES) if mode == entry else row for mode, row in enumerate(routing))
    faulty = tuple(output_row("") if mode == withheld else CLEAN for mode in range(size))
    outcomes = {}
    for name, table, expected in (("stationary", routing, UNSAFE), ("after_publication_change", changed, SAFE)):
        commands = (0,) * (size - 1)
        path = walk(table, commands, entry)
        literal = tuple(tuple((target,) for target in row) for row in table)
        records, samples, _ = survey_path(literal, faulty, commands, path, "00")
        check_replay(classify(records), expected, "the timed gate faces different futures after an identical history")
        outcomes[name] = {"path": path, "records": samples, "timed_decision": expected,
                          "coverage_complete": len(set(path)) == size}
    check_replay(outcomes["after_publication_change"]["path"], [entry] * size,
                 "the removed route can now hide the fault indefinitely")
    return {"history": trace, "published": [{"floor": (1, d), **publications[d]} for d in denominators],
            "hidden_fault": faulty, "future": outcomes}


def evidence(certified_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(certified_path, plan["attribution_certified_routing_sha256"])
    check_replay(source["study"], "attribution-certified-routing", "pinned coverage bound for true certificates")
    denominators = [d for n, d in plan["floors"] if n == 1]
    check_replay(len(denominators), len(plan["floors"]), "the exact mixture supports reciprocal floors")
    size, commands = plan["sources"], plan["commands"]
    routing = tuple(tuple(row) for row in plan["end_to_end_routing"])
    check_replay((len(routing), len(MOVES)), (size, commands), "same finite edge catalogue")
    tests = size * commands * (size - 1) * len(denominators)
    alpha = Fraction(*plan["family_error"])
    threshold = tests / alpha
    studies = [trial_power(plan, d, threshold) for d in denominators]
    budgets = []
    for row in source["risk"]:
        if row["floor"][1] in denominators:
            bound = next(item for item in row["thresholds"] if item["risk_limit"] == [1, 100])
            budgets.append({"floor": row["floor"], "additional_moves": bound["first_budget"]["moves"],
                            "certification_error": fraction_pair(alpha), "conditional_omission": (1, 100),
                            "combined_error_bound": fraction_pair(alpha + Fraction(1, 100))})
    return {"study": "attribution-sequential-routes", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "tests": tests, "threshold": fraction_pair(threshold), "power": studies,
            "learned_certificate": continuation_control(routing, denominators, threshold), "combined_budgets": budgets}


def verify_attribution_sequential_routes(stored, certified_path):
    expected = read_json(canonical_json(evidence(certified_path)))
    check_replay(stored, expected, "sequential route certification and persistence counterfactual")
    return expected["tests"]

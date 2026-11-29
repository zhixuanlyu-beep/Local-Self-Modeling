"""Exact rate and deadline audits for a shared task-blind memory."""

from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

from .attribution_route_revocation_study import allocation_weight
from .attribution_sequential_routes_study import fraction_pair
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .renewal_information_rate_study import receipt_masses, threshold_exponent
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "late-task-memory.json"
TARGETS = (0, 1)
STATES = (0, 1, 2)
ACTIONS = (0, 1)
STEP_MASS = 24


def full_rates(tensor):
    return tuple(sum(max(actions) for actions in target) for target in tensor)


def rate_point(tensor, encoder, decoder):
    return tuple(sum(tensor[t][s][decoder[t][encoder[s]]] for s in STATES) for t in TARGETS)


@lru_cache(maxsize=None)
def memory_tables(symbols):
    encoders = tuple(product(range(symbols), repeat=len(STATES)))
    action_rows = tuple(product(ACTIONS, repeat=symbols))
    return encoders, tuple(product(action_rows, repeat=len(TARGETS)))


def attainable_points(tensor, symbols):
    encoders, decoders = memory_tables(symbols)
    for decoder in decoders:
        yield {rate_point(tensor, writer, decoder): (writer, decoder) for writer in encoders}


@lru_cache(maxsize=None)
def primal(support):
    first = max(support, key=min)
    best = Fraction(min(first)), ((Fraction(1), first),)
    for first, second in combinations(support, 2):
        left, right = first[0] - first[1], second[0] - second[1]
        if left * right < 0:
            mix = Fraction(-right, left - right)
            height = mix * first[0] + (1 - mix) * second[0]
            if height > best[0]:
                best = height, ((mix, first), (1 - mix, second))
    return best


@lru_cache(maxsize=None)
def dual(support):
    slopes = [(first - second, second) for first, second in support]
    weights = {Fraction(0), Fraction(1)}
    for (a, b), (c, d) in combinations(slopes, 2):
        if a != c:
            weight = Fraction(d - b, a - c)
            if 0 < weight < 1:
                weights.add(weight)
    return min(max(slope * weight + offset for slope, offset in slopes) for weight in weights)


def optimize(points):
    support = tuple(sorted(points))
    rate, fractions = primal(support)
    check_replay(rate, dual(support), "independent scalarization checks the memory rate frontier")
    return rate, tuple((weight, *points[point]) for weight, point in fractions)


def best_deterministic(points):
    point = max(sorted(points), key=min)
    return Fraction(min(point)), ((Fraction(1), *points[point]),)


def analyze(tensor, include_full=False):
    zero_bits = {point: witness for table in attainable_points(tensor, 1) for point, witness in table.items()}
    two_symbols = tuple(attainable_points(tensor, 2))
    combined = {point: witness for table in two_symbols for point, witness in table.items()}
    result = {
        "one_symbol": best_deterministic(zero_bits),
        "deterministic_bit": best_deterministic(combined),
        "randomized_bit": max((optimize(table) for table in two_symbols), key=lambda result: result[0]),
        "public_phase_bit": optimize(combined),
    }
    if include_full:
        all_tables = {point: witness for table in attainable_points(tensor, 3) for point, witness in table.items()}
        result["three_symbols"] = best_deterministic(all_tables)
        check_replay(result["three_symbols"][0], Fraction(min(full_rates(tensor))), "full alphabet achieves both oracle rates")
    return result


def binary_grid(units):
    digest = EvidenceDigest()
    counts = defaultdict(int)
    for flat in product(units, repeat=12):
        tensor = tuple(tuple((flat[6 * t + 2 * s], flat[6 * t + 2 * s + 1]) for s in STATES) for t in TARGETS)
        full = min(full_rates(tensor))
        protocols = analyze(tensor)
        rates = [rate for rate, _ in protocols.values()]
        check_replay(rates, sorted(rates), "access improvements can only relax the bottleneck")
        check_replay(rates[-1] <= full, True, "no encoder exceeds complete entry information")
        counts["all_targets_have_information"] += full > 0
        counts["randomized_improves_on_deterministic"] += rates[2] > rates[1]
        counts["public_phase_improves_on_stationary_randomized"] += rates[3] > rates[2]
        counts["stationary_randomized_loses_information"] += rates[2] < full
        digest.record([flat, full, [fraction_pair(value) for value in rates]])
    return {**digest.summary(), **counts}


def measured_information(tensor, writer, decoder, target):
    information = Fraction(0)
    for state in STATES:
        action = decoder[target][writer[state]]
        bits = tensor[target][state][action]
        null, alternative = (receipt_masses(bits, law) for law in (0, 1))
        check_replay(sum(null.values()), 16, "null receipt normalization")
        check_replay(sum(alternative.values()), 16, "alternative receipt normalization")
        for exponent, null_weight in null.items():
            check_replay(Fraction(alternative[exponent], null_weight), Fraction(3) ** exponent,
                         "physical receipt likelihood ratio matches the recorded exponent")
        information += Fraction(sum(k * mass for k, mass in alternative.items()), 16 * len(STATES))
    return information


def physical_examples(plan):
    cases = {}
    for name, example in plan["stationary_examples"].items():
        tensor = example["conditional_information"]
        strategies = analyze(tensor, include_full=True)
        full = min(full_rates(tensor))
        cases[name] = {}
        for strategy, (optimum, witnesses) in strategies.items():
            fraction = fraction_pair(optimum / full)
            check_replay(fraction, tuple(example["predicted_relative_rates"][strategy]), "preregistered relative information rate")
            gains = [sum(weight * measured_information(tensor, writer, decoder, t) for weight, writer, decoder in witnesses)
                     for t in TARGETS]
            check_replay(min(gains), optimum / (2 * len(STATES)), "the physical outcome laws attain the optimized rate")
            cases[name][strategy] = {
                "relative_rate": fraction, "rates_in_log_three_units": tuple(map(fraction_pair, gains)),
                "witnesses": [{"weight": fraction_pair(weight), "writer": writer, "decoder": decoder}
                              for weight, writer, decoder in witnesses],
            }
    return cases


def compatible_writer(sets, writer):
    classes = defaultdict(list)
    for maximizers, symbol in zip(sets, writer):
        classes[symbol].append(maximizers)
    return all(set.intersection(*group) for group in classes.values())


def pairwise_trap(plan):
    sets = tuple(map(set, plan["pairwise_trap"]["maximizers"]))
    check_replay(all(a & b for a, b in combinations(sets, 2)), True, "all pairs share an optimal action")
    check_replay(bool(set.intersection(*sets)), False, "the complete class shares no optimal action")
    symbols = next(k for k in range(1, len(sets) + 1)
                   if any(compatible_writer(sets, writer) for writer in product(range(k), repeat=len(sets))))
    check_replay(symbols, plan["pairwise_trap"]["minimum_full_rate_symbols"], "whole-class compatibility finds the exact symbol count")
    return {"all_pairs_compatible": True, "whole_class_compatible": False, "minimum_symbols": symbols}


def step_distribution(tensor, writers, decoder, target, law):
    distribution = defaultdict(Fraction)
    for weight, writer in writers:
        for state in STATES:
            action = decoder[target][writer[state]]
            for exponent, mass in receipt_masses(tensor[target][state][action], law).items():
                distribution[exponent] += weight * Fraction(mass, 16 * len(STATES))
    exact = {k: p * STEP_MASS for k, p in distribution.items()}
    check_replay(all(p.denominator == 1 for p in exact.values()), True, "integer probe masses represent the physical lottery")
    masses = {k: int(p) for k, p in exact.items()}
    check_replay(sum(masses.values()), STEP_MASS, "physical probe probabilities normalize")
    return masses


def add_probe(distribution, receipt):
    next_distribution = defaultdict(int)
    for total, count in distribution.items():
        for exponent, mass in receipt.items():
            next_distribution[total + exponent] += count * mass
    return next_distribution


def deadline_replay(label, tensor, schedule, decoder, plan):
    rounds = [{"epoch": j} for j in plan["epochs"]]
    for row in rounds:
        spend = Fraction(*plan["lifetime_error"]) * allocation_weight("dyadic", row["epoch"] - 1)
        row.update({"spending": fraction_pair(spend), "cutoff": threshold_exponent(spend), "first_budget": None})
    outcomes = [[{0: 1}, {0: 1}] for _ in TARGETS]
    total = 1
    steps = [[[step_distribution(tensor, phase, decoder, t, law) for law in (0, 1)] for t in TARGETS] for phase in schedule]
    requested_power = 1 - Fraction(*plan["miss_probability"])
    for trials in range(1, plan["horizon"] + 1):
        total *= STEP_MASS
        phase = steps[(trials - 1) % len(schedule)]
        outcomes = [[add_probe(dist, row) for dist, row in zip(pair, phase[t])] for t, pair in enumerate(outcomes)]
        for null, alternative in outcomes:
            check_replay((sum(null.values()), sum(alternative.values())), (total, total), "total mass after physical moves")
            check_replay(set(null), set(alternative), "common support of both accumulated likelihoods")
            for k, count in null.items():
                if k < 0:
                    check_replay(alternative[k] * 3 ** -k, count, "exact cumulative negative likelihood exponent")
                else:
                    check_replay(alternative[k], count * 3 ** k, "exact cumulative nonnegative likelihood exponent")
        for row in rounds:
            if row["first_budget"] is None:
                cutoff = row["cutoff"]
                power = [Fraction(sum(v for k, v in alt.items() if k >= cutoff), total) for _, alt in outcomes]
                if min(power) >= requested_power:
                    false_alarm = [Fraction(sum(v for k, v in null.items() if k >= cutoff), total) for null, _ in outcomes]
                    check_replay(max(false_alarm) <= Fraction(*row["spending"]), True, "the exact all-target risk respects its allocation")
                    row["first_budget"] = {"probes": trials, "power": tuple(map(fraction_pair, power)),
                                           "false_alarm": tuple(map(fraction_pair, false_alarm))}
        if all(row["first_budget"] for row in rounds):
            break
    return {"strategy": label, "epochs": rounds}


def deadlines(plan):
    tensor = plan["stationary_examples"]["three_conflicting_profiles"]["conditional_information"]
    fully_informed = (((Fraction(1), (0, 1, 2)),),)
    oracle_decoder = ((1, 0, 0), (0, 1, 0))
    fixed = ((Fraction(1), (1, 0, 0)),)
    other = ((Fraction(1), (1, 0, 1)),)
    bit_decoder = ((0, 1), (1, 0))
    randomized = tuple((Fraction(1, 2), writer) for _, writer in fixed + other)
    strategies = {
        "three_symbols": (fully_informed, oracle_decoder),
        "deterministic_bit": ((fixed,), bit_decoder),
        "randomized_bit": ((randomized,), bit_decoder),
        "public_phase_bit": ((fixed, other), bit_decoder),
    }
    results = [deadline_replay(label, tensor, schedule, decoder, plan) for label, (schedule, decoder) in strategies.items()]
    early_bit = {"strategy": "early_target_bit", "targets": []}
    for target in TARGETS:
        writer = oracle_decoder[target]
        # Only this target is used, so the audit can use its receipt law in both slots.
        audit_tensor = (tensor[target], tensor[target])
        result = deadline_replay("early_target_bit", audit_tensor, (((Fraction(1), writer),),), ((0, 1), (0, 1)), plan)
        check_replay(result["epochs"], results[0]["epochs"], "showing the target before one bit is written restores both budgets")
        early_bit["targets"].append({"target": target, "writer": writer, "epochs": result["epochs"]})
    return results + [early_bit]


def evidence(feedback_report):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    baseline = load(feedback_report, plan["external_feedback_sha256"])
    check_replay(baseline["study"], "external-feedback-validation", "pinned external feedback study")
    check_replay((plan["uniform_state_count"], plan["actions"], plan["late_targets"]),
                 (len(STATES), len(ACTIONS), len(TARGETS)), "registered finite experiment dimensions")
    return {"study": "late-task-memory", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "grid": binary_grid(plan["grid_information_units"]), "examples": physical_examples(plan),
            "pairwise_trap": pairwise_trap(plan), "deadlines": deadlines(plan)}


def verify_late_task_memory(stored, feedback_report):
    expected = read_json(canonical_json(evidence(feedback_report)))
    check_replay(stored, expected, "late tasks, shared memory, and exact certification deadlines")
    return expected["grid"]["cases"]

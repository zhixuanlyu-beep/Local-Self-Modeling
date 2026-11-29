"""Check controlled equality testing when the contemporary reference is unknown."""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
from math import comb, exp, isqrt, log, log1p
from pathlib import Path

from .attribution_route_revocation_study import allocation_weight
from .attribution_sequential_routes_study import fraction_pair
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "unknown-reference.json"


def entropy(p):
    return -p * log(p) - (1 - p) * log1p(-p)


def relative_entropy(p, q):
    return p * log(p / q) + (1 - p) * log((1 - p) / (1 - q))


def optimal_allocation(p, q):
    if p == q:
        return 0.5, float(p)
    midpoint = 1 / (1 + exp((entropy(p) - entropy(q)) / (p - q)))
    weight = (midpoint - q) / (p - q)
    return weight, midpoint


def equalizer_by_bisection(p, q):
    lower, upper = sorted((p, q))
    left_rate, right_rate = lower, upper
    for _ in range(64):
        middle = (lower + upper) / 2
        if relative_entropy(left_rate, middle) < relative_entropy(right_rate, middle):
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2


def radius_certificate(p, q, tolerance):
    p, q = float(p), float(q)
    weight, candidate = optimal_allocation(p, q)
    independent = equalizer_by_bisection(p, q)
    gain = relative_entropy(p, candidate)
    residuals = (candidate - independent, gain - relative_entropy(q, candidate),
                 gain - (entropy(candidate) - weight * entropy(p) - (1 - weight) * entropy(q)))
    check_replay(0 < weight < 1 and all(abs(value) < tolerance for value in residuals), True,
                 "capacity allocation and least favorable common law agree")
    balanced = entropy((p + q) / 2) - (entropy(p) + entropy(q)) / 2
    check_replay(gain >= balanced - tolerance, True, "the optimized allocation dominates a balanced allocation in rate")
    return {"reference_fraction": round(weight, 13), "equalizer": round(candidate, 13),
            "capacity": round(gain, 13), "balanced_rate": round(balanced, 13),
            "known_reference_rate": round(relative_entropy(q, p), 13)}


def radius_grid(denominator, tolerance):
    digest = EvidenceDigest()
    for p, q in combinations((Fraction(k, denominator) for k in range(1, denominator)), 2):
        digest.record([fraction_pair(p), fraction_pair(q), radius_certificate(p, q, tolerance)])
    return digest.summary()


@lru_cache(maxsize=None)
def binomial_coefficients(trials):
    return tuple(comb(trials, successes) for successes in range(trials + 1))


def conditional_e_parts(reference_count, current_count, reference_hits, current_hits):
    pooled = reference_hits + current_hits
    compatible_count = min(reference_count, pooled) - max(0, pooled - current_count) + 1
    numerator = binomial_coefficients(reference_count + current_count)[pooled]
    denominator = (compatible_count * binomial_coefficients(reference_count)[reference_hits]
                   * binomial_coefficients(current_count)[current_hits])
    return numerator, denominator


def trajectory_audit(trials):
    by_total = Counter()
    by_table = Counter()
    reference_count = trials // 2 - 1
    current_count = trials - reference_count
    for word in product((0, 1), repeat=trials):
        hits = (sum(word[:reference_count]), sum(word[reference_count:]))
        by_total[sum(hits)] += 1
        by_table[hits] += 1
    tables_per_pool = Counter(map(sum, by_table))
    summed_e = defaultdict(Fraction)
    for hits, multiplicity in by_table.items():
        pooled = sum(hits)
        expected = Fraction(by_total[pooled], tables_per_pool[pooled] * multiplicity)
        obtained = Fraction(*conditional_e_parts(reference_count, current_count, *hits))
        check_replay(obtained, expected, "complete trajectories independently reproduce the count-table e-value")
        summed_e[pooled] += obtained * Fraction(multiplicity, by_total[pooled])
    check_replay(all(value == 1 for value in summed_e.values()), True, "the conditional null mean is exactly one")
    return {"full_sequences": 2 ** trials, "tables": len(by_table), "pooled_totals": len(by_total)}


def episode_levels(plan):
    alpha = Fraction(*plan["lifetime_error"])
    return tuple((epoch, alpha * allocation_weight("dyadic", epoch - 1)) for epoch in plan["epochs"])


def rejection_cells(reference_count, current_count, levels):
    rejecting = {epoch: [] for epoch, _ in levels}
    for reference_hits in range(reference_count + 1):
        for current_hits in range(current_count + 1):
            numerator, denominator = conditional_e_parts(reference_count, current_count, reference_hits, current_hits)
            for epoch, alpha in levels:
                if numerator * alpha.numerator >= denominator * alpha.denominator:
                    rejecting[epoch].append((reference_hits, current_hits))
                else:
                    break
    return rejecting


@lru_cache(maxsize=None)
def binomial_masses(trials, probability):
    numerator, denominator = probability.numerator, probability.denominator
    masses = tuple(cases * numerator ** successes * (denominator - numerator) ** (trials - successes)
                   for successes, cases in enumerate(binomial_coefficients(trials)))
    return masses, denominator ** trials


def event_probability(cells, reference_count, current_count, p, q):
    reference, ref_denominator = binomial_masses(reference_count, p)
    current, cur_denominator = binomial_masses(current_count, q)
    return Fraction(sum(reference[i] * current[j] for i, j in cells), ref_denominator * cur_denominator)


def fixed_metrics(reference_count, current_count, pair, nulls, levels):
    cells = rejection_cells(reference_count, current_count, levels)
    return {epoch: (event_probability(cells[epoch], reference_count, current_count, *pair),
                    tuple(event_probability(cells[epoch], reference_count, current_count, r, r) for r in nulls))
            for epoch, _ in levels}


def metric_rows(metrics, levels, beta, guaranteed):
    rows = []
    for epoch, spend in levels:
        power, null = metrics[epoch]
        if guaranteed:
            check_replay(max(null) <= spend, True, "the exact null grid is inside the conditional risk bound")
        rows.append({"epoch": epoch, "spending": fraction_pair(spend), "power": fraction_pair(power),
                     "null_risk": tuple(map(fraction_pair, null)), "eligible_power": power >= 1 - beta})
    return rows


def known_reference_metrics(total, p, q, nulls, levels):
    ratio = q / p
    complement = (1 - q) / (1 - p)
    weights = tuple(complement ** (total - hits) * ratio ** hits for hits in range(total + 1))
    metrics = {}
    for epoch, spend in levels:
        accepted = tuple(i for i, likelihood in enumerate(weights) if likelihood * spend >= 1)
        results = []
        for r in (q, p, *nulls):
            mass, denominator = binomial_masses(total, r)
            results.append(Fraction(sum(mass[i] for i in accepted), denominator))
        power, correct_null, *risk = results
        check_replay(correct_null <= spend, True, "the known reference test is valid for its configured null")
        metrics[epoch] = (power, tuple(risk))
    return metrics


def reference_allocation(total, weight):
    return max(1, min(total - 1, round(total * weight)))


def pilot_groups(pilot_count, scored_count):
    outcomes = defaultdict(list)
    for i in range(pilot_count + 1):
        for j in range(pilot_count + 1):
            p = (i + 1) / (pilot_count + 2)
            q = (j + 1) / (pilot_count + 2)
            weight, _ = optimal_allocation(p, q)
            outcomes[reference_allocation(scored_count, weight)].append((i, j))
    return outcomes


def pilot_metrics(total, pair, nulls, levels):
    pilot_count = isqrt(total - 1) + 1
    scored = total - 2 * pilot_count
    groups = pilot_groups(pilot_count, scored)
    metrics = {epoch: [Fraction(0)] * (1 + len(nulls)) for epoch, _ in levels}
    selection_totals = [Fraction(0)] * (1 + len(nulls))
    for reference_count, outcomes in groups.items():
        chances = [event_probability(outcomes, pilot_count, pilot_count, p, q)
                   for p, q in (pair, *((r, r) for r in nulls))]
        conditional = fixed_metrics(reference_count, scored - reference_count, pair, nulls, levels)
        selection_totals = [old + chance for old, chance in zip(selection_totals, chances)]
        for epoch, spend in levels:
            power, null = conditional[epoch]
            check_replay(max(null) <= spend, True, "each selected allocation preserves the null spending")
            metrics[epoch] = [previous + chance * outcome for previous, chance, outcome
                              in zip(metrics[epoch], chances, (power, *null))]
    check_replay(all(chance == 1 for chance in selection_totals), True, "exact pilot selection law normalizes")
    return {epoch: (values[0], values[1:]) for epoch, values in metrics.items()}, (min(groups), max(groups))


def example_results(plan, pair, rates):
    levels = episode_levels(plan)
    beta = Fraction(*plan["miss_probability"])
    nulls = tuple(Fraction(*r) for r in plan["null_grid"])
    static = []
    for n in plan["budgets"]:
        allocations = {"balanced": n // 2, "optimal_split": reference_allocation(n, rates["reference_fraction"]),
                       "capped_reference": plan["capped_reference_count"]}
        result = {}
        computed = {}
        for name, count in allocations.items():
            if count not in computed:
                metrics = fixed_metrics(count, n - count, pair, nulls, levels)
                computed[count] = metric_rows(metrics, levels, beta, True)
            result[name] = {"reference_moves": count, "epochs": computed[count]}
        known = known_reference_metrics(n, *pair, nulls, levels)
        result["assumed_known_reference"] = {"reference_moves": 0, "epochs": metric_rows(known, levels, beta, False)}
        static.append({"moves": n, "policies": result})
    pilots = []
    for n in plan["pilot_budgets"]:
        metrics, counts = pilot_metrics(n, pair, nulls, levels)
        pilots.append({"moves": n, "scored_reference_range": counts, "epochs": metric_rows(metrics, levels, beta, True)})
    return {"conditional_test": static, "pilot_then_test": pilots}


def interleaving_check(plan):
    """Exploratory check of a null whose next response depends on its past."""
    trials = plan["independent_sequence_probe_count"]
    favorable_counts = Counter()
    for commands in product((0, 1), repeat=trials):
        previous_command, previous_receipt = 0, 0
        favorable = 0
        for step, command in enumerate(commands):
            receipt = previous_command ^ previous_receipt ^ (step % 2)
            favorable += command == receipt
            previous_command, previous_receipt = command, receipt
        favorable_counts[favorable] += 1
    check_replay(tuple(favorable_counts[i] for i in range(trials + 1)), binomial_coefficients(trials),
                 "predictable response drift leaves the interleaved score law unchanged")
    check_replay(sum(mass * 3 ** hits for hits, mass in favorable_counts.items()), 4 ** trials,
                 "exact null mean of the product score is one")

    levels = episode_levels(plan)
    metrics = []
    for n in plan["budgets"]:
        null, null_denominator = binomial_masses(n, Fraction(1, 2))
        alternative, alternative_denominator = binomial_masses(n, Fraction(3, 4))
        rows = []
        for epoch, spending in levels:
            accepted = [k for k in range(n + 1) if spending.numerator * 3 ** k >= spending.denominator * 2 ** n]
            false_alarm = Fraction(sum(null[k] for k in accepted), null_denominator)
            power = Fraction(sum(alternative[k] for k in accepted), alternative_denominator)
            check_replay(false_alarm <= spending, True, "exact interleaving risk satisfies its allocation")
            rows.append({"epoch": epoch, "power": fraction_pair(power), "false_alarm": fraction_pair(false_alarm)})
        metrics.append({"moves": n, "epochs": rows})
    return {"checked_complete_command_sequences": 2 ** trials, "exact_probabilities": metrics}


def evidence(memory_report):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(memory_report, plan["late_task_memory_sha256"])
    check_replay(source["study"], "late-task-memory", "pinned late-task memory baseline")
    examples = {}
    for name, rates in plan["examples"].items():
        pair = tuple(Fraction(*value) for value in rates)
        certificate = radius_certificate(*pair, plan["radius_tolerance"])
        examples[name] = {"radius": certificate, **example_results(plan, pair, certificate)}
    return {"study": "unknown-reference", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "null_grid": plan["null_grid"], "radius_grid": radius_grid(plan["radius_grid_denominator"], plan["radius_tolerance"]),
            "trajectory_audit": trajectory_audit(plan["independent_sequence_probe_count"]), "examples": examples,
            "exploratory_randomized_interleaving": interleaving_check(plan)}


def verify_unknown_reference(stored, memory_report):
    expected = read_json(canonical_json(evidence(memory_report)))
    check_replay(stored, expected, "unknown-reference information and exact conditional calibration")
    return expected["radius_grid"]["cases"]

"""Compute exact finite calibration risk under uniformly randomized selector moves."""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
from math import prod
from pathlib import Path

from .attribution_blind_coverage_study import CLEAN, output_row, reference_records
from .attribution_calibration_study import SAFE, UNSAFE, classify
from .attribution_coverage_study import MOVES
from .attribution_live_coverage_study import reachable, walk
from .attribution_uncertain_coverage_study import modes_of, survey_path
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "attribution-random-coverage.json"
SCALE = 12  # Common denominator for choosing one of two moves and one of up to three successors.


def row_weights(outcomes, size):
    return tuple(sum(SCALE // (len(MOVES) * len(choices)) for choices in outcomes if target in choices)
                 for target in range(size))


def kernel_census(size):
    choices = tuple(modes_of(mask) for mask in range(1, 1 << size))
    rows = Counter(row_weights(outcomes, size) for outcomes in product(choices, repeat=len(MOVES)))
    for kernel in product(rows, repeat=size):
        yield kernel, prod(rows[row] for row in kernel)


def union_graph(kernel):
    return tuple(tuple(target for target, weight in enumerate(row) if weight) for row in kernel)


def product_can_finish(graph):
    """Every reachable incomplete state must have a path to a complete visit set."""
    size = len(graph)
    complete = (1 << size) - 1
    roots = [(mode, 1 << mode) for mode in range(size)]
    pending, seen = list(roots), set(roots)
    incoming, finished = defaultdict(set), set()
    while pending:
        state = pending.pop()
        mode, visited = state
        if visited == complete:
            finished.add(state)
            continue
        for target in graph[mode]:
            after = (target, visited | (1 << target))
            incoming[after].add(state)
            if after not in seen:
                seen.add(after)
                pending.append(after)
    pending = list(finished)
    while pending:
        for earlier in incoming[pending.pop()] - finished:
            finished.add(earlier)
            pending.append(earlier)
    return finished == seen


def survival_terms(kernel, entry):
    """Inclusion-exclusion over the states that may still have gone unvisited."""
    size = len(kernel)
    targets = tuple(mode for mode in range(size) if mode != entry)
    terms = []
    for count in range(1, len(targets) + 1):
        for missing in combinations(targets, count):
            allowed = tuple(mode for mode in range(size) if mode not in missing)
            restricted = tuple(tuple(kernel[mode][after] for after in allowed) for mode in allowed)
            terms.append((1 if count % 2 else -1, restricted, allowed.index(entry)))
    return tuple(sorted(terms))


def matrix_product(left, right):
    return tuple(tuple(sum(a * b for a, b in zip(row, column)) for column in zip(*right)) for row in left)


@lru_cache(maxsize=None)
def matrix_power(matrix, exponent):
    if exponent == 0:
        return tuple(tuple(int(i == j) for j in range(len(matrix))) for i in range(len(matrix)))
    half = matrix_power(matrix, exponent // 2)
    squared = matrix_product(half, half)
    return matrix_product(squared, matrix) if exponent % 2 else squared


@lru_cache(maxsize=None)
def survival_mass(matrix, horizon):
    return tuple(map(sum, matrix_power(matrix, horizon)))


def failure_mass(terms, horizon):
    return sum(sign * survival_mass(matrix, horizon)[entry] for sign, matrix, entry in terms)


def literal_distribution(kernel, entry, horizon):
    distribution = {(entry, 1 << entry): 1}
    for _ in range(horizon):
        next_distribution = defaultdict(int)
        for (mode, visited), mass in distribution.items():
            for target, weight in enumerate(kernel[mode]):
                if weight:
                    next_distribution[target, visited | (1 << target)] += mass * weight
        distribution = next_distribution
    return distribution


def literal_failure(distribution, size):
    return sum(mass for (_, visited), mass in distribution.items() if visited.bit_count() < size)


def census(sizes, baseline):
    digest, cases, signatures = EvidenceDigest(), [], {}
    for size in sizes:
        totals = Counter()
        for kernel, multiplicity in kernel_census(size):
            graph = union_graph(kernel)
            strong = all(len(reachable(graph, entry)) == size for entry in range(size))
            check_replay(product_can_finish(graph), strong, "finite Markov coverage agrees with the visited-state graph")
            totals["kernels"] += 1
            totals["tables"] += multiplicity
            if strong:
                totals["almost_sure_kernels"] += 1
                totals["almost_sure_tables"] += multiplicity
                for entry in range(size):
                    terms = survival_terms(kernel, entry)
                    signatures.setdefault(terms, (kernel, entry))
                    expected = literal_failure(literal_distribution(kernel, entry, 4), size)
                    check_replay(failure_mass(terms, 4), expected, "every eligible kernel agrees with exact product propagation")
            digest.record([kernel, multiplicity, strong])
        cases.append({"size": size, **totals})
    check_replay([row["tables"] for row in cases], [row["tables"] for row in baseline], "prior labelled table multiplicities")
    check_replay([row["almost_sure_tables"] for row in cases], [row["possible"] for row in baseline],
                 "all and only the strongly connected support tables gain an almost-sure guarantee")
    return {**digest.summary(), "by_size": cases}, signatures


def fault_witness(size, entry):
    if size < 3:
        target = 1 - entry if size == 2 else 0
        return tuple(output_row("") if mode == target else CLEAN for mode in range(size))
    even, odd = (mode for mode in range(size) if mode != entry)
    quiet = ("", "b", "", "b")
    rows = [quiet] * size
    rows[even] = ("a", "b", "", "b")
    rows[odd] = ("", "a", "", "b")
    return tuple(rows)


def risk_envelope(signatures, horizons, risk_levels):
    @lru_cache(maxsize=None)
    def worst(horizon):
        terms = max(signatures, key=lambda candidate: failure_mass(candidate, horizon))
        numerator, denominator = failure_mass(terms, horizon), SCALE ** horizon
        kernel, entry = signatures[terms]
        size = len(kernel)
        distribution = literal_distribution(kernel, entry, horizon)
        check_replay(sum(distribution.values()), denominator, "probability mass is exact")
        check_replay(literal_failure(distribution, size), numerator, "the reported maximum has a literal physical witness")
        poisoned = fault_witness(size, entry)
        check_replay(classify(reference_records(poisoned, range(size))), UNSAFE, "the witness must be unsafe at full coverage")
        accepts = sum(mass for (_, visited), mass in distribution.items()
                      if classify(reference_records(poisoned, modes_of(visited))) == SAFE)
        check_replay(accepts, numerator, "false acceptance attains the worst noncoverage risk")
        risk = Fraction(numerator, denominator)
        return {"moves": horizon, "probability": (risk.numerator, risk.denominator),
                "kernel": kernel, "entry": entry, "unsafe_receipts": poisoned}

    thresholds = []
    for level in risk_levels:
        limit = Fraction(*level)
        lo, hi = -1, 1
        while Fraction(*worst(hi)["probability"]) > limit:
            lo, hi = hi, 2 * hi
        while hi - lo > 1:
            mid = (hi + lo) // 2
            if Fraction(*worst(mid)["probability"]) <= limit:
                hi = mid
            else:
                lo = mid
        thresholds.append({"risk_limit": level, "first_budget": worst(hi), "previous_budget": worst(hi - 1) if hi else None})
    return {"denominator_per_move": SCALE, "distinct_survival_signatures": len(signatures),
            "horizons": [worst(horizon) for horizon in horizons], "thresholds": thresholds}


def probability_controls(horizons):
    routing = ((1, 2), (2, 0), (0, 1))
    rows = tuple(tuple((after,) for after in row) for row in routing)
    kernel = tuple(row_weights(row, len(routing)) for row in rows)
    phase_path = walk(routing, MOVES * 12)
    check_replay(set(phase_path), {0, 1}, "alternating commands forever can hide the third mode")
    checks = []
    for horizon in horizons:
        distribution = literal_distribution(kernel, 0, horizon)
        miss_target = sum(mass for (_, visited), mass in distribution.items() if not (visited & 4))
        check_replay(Fraction(miss_target, SCALE ** horizon), Fraction(1, 2 ** horizon),
                     "private random commands eliminate the alternating phase lock almost surely")
        summable = prod((1 - Fraction(1, 2 ** (step + 2)) for step in range(horizon)), start=Fraction(1))
        harmonic = prod((1 - Fraction(1, step + 2) for step in range(horizon)), start=Fraction(1))
        check_replay(summable >= Fraction(1, 2), True, "pointwise positive but summable progress can miss forever")
        check_replay(harmonic, Fraction(1, horizon + 1), "almost-sure harmonic progress has a heavy tail")
        checks.append({"moves": horizon, "summable_survival": (summable.numerator, summable.denominator),
                       "harmonic_survival": (harmonic.numerator, harmonic.denominator)})
    physical = EvidenceDigest()
    poisoned = fault_witness(len(routing), 0)
    for word in product(MOVES, repeat=4):
        path = walk(routing, word)
        measured, samples, after = survey_path(rows, poisoned, word, path, "00")
        check_replay(classify(measured) == SAFE, len(set(path)) < len(routing),
                     "physical calibration accepts the unsafe rule exactly when its two witnesses are not both visited")
        physical.record([word, path, samples, after])
    return {"alternating_routing": routing, "alternating_trace": phase_path, "hazards": checks,
            "physical_calibration": physical.summary()}


def evidence(uncertain_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(uncertain_path, plan["attribution_uncertain_coverage_sha256"])
    check_replay(source["study"], "attribution-uncertain-coverage", "pinned arbitrary-outcome baseline")
    grid, signatures = census(plan["selector_sizes"], source["census"]["by_size"])
    return {"study": "attribution-random-coverage", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "census": grid, "exact_risk": risk_envelope(signatures, plan["horizons"], plan["risk_levels"]),
            "controls": probability_controls(plan["horizons"])}


def verify_attribution_random_coverage(stored, uncertain_path):
    expected = read_json(canonical_json(evidence(uncertain_path)))
    check_replay(stored, expected, "almost-sure coverage and exact timed certification risk")
    return sum(row["tables"] for row in expected["census"]["by_size"])

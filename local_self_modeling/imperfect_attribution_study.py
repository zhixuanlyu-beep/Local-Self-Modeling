"""Audit causal attribution when a matched control can leak."""

from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import sqrt
from pathlib import Path

from .attribution_sequential_routes_study import fraction_pair
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .unknown_reference_study import binomial_masses, episode_levels, relative_entropy
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "imperfect-attribution.json"
CONTRAST = (1, -1, -1, 1)
ARMS = range(len(CONTRAST))


def contrast(profile):
    return sum(sign * value for sign, value in zip(CONTRAST, profile))


@lru_cache(maxsize=None)
def null_vertices(leakage, bounds):
    low, high = bounds
    vertices = {corner for corner in product(bounds, repeat=len(CONTRAST)) if abs(contrast(corner)) <= leakage}
    for free in ARMS:
        for fixed in product(bounds, repeat=len(CONTRAST) - 1):
            row = list(fixed)
            row.insert(free, 0)
            delta = contrast(row)
            for boundary in (-leakage, leakage):
                row[free] = (boundary - delta) / CONTRAST[free]
                if low <= row[free] <= high:
                    vertices.add(tuple(row))
    return tuple(sorted(vertices))


def kl_ball_edge(probability, bound, radius):
    if relative_entropy(probability, bound) <= radius:
        return bound
    near, far = probability, bound
    for _ in range(45):
        estimate = (near + far) / 2
        if relative_entropy(probability, estimate) <= radius:
            near = estimate
        else:
            far = estimate
    return near


def saddle(profile, leakage, bounds):
    profile = tuple(map(float, profile))
    bounds = tuple(map(float, bounds))
    delta = contrast(profile)
    if abs(delta) <= leakage + 1e-14:
        return 0.0, profile, (0.25,) * len(CONTRAST)
    orientation = 1 if delta > 0 else -1
    targets = tuple(bounds[0] if sign * orientation > 0 else bounds[1] for sign in CONTRAST)
    lower = 0.0
    upper = max(relative_entropy(p, r) for p, r in zip(profile, targets))
    for _ in range(48):
        radius = (lower + upper) / 2
        closest = tuple(kl_ball_edge(p, end, radius) for p, end in zip(profile, targets))
        if orientation * contrast(closest) > leakage:
            lower = radius
        else:
            upper = radius
    closest = tuple(kl_ball_edge(p, end, upper) for p, end in zip(profile, targets))
    inverse_slopes = tuple(0.0 if r == end else r * (1 - r) / abs(p - r)
                           for p, r, end in zip(profile, closest, targets))
    weight_sum = sum(inverse_slopes)
    return upper, closest, tuple(weight / weight_sum for weight in inverse_slopes)


def mean_factor(profile, alternative, null, weights):
    return sum(w * (r * p / q + (1 - r) * (1 - p) / (1 - q))
               for r, p, q, w in zip(profile, alternative, null, weights))


def verify_saddle(profile, leakage, bounds, result):
    radius, closest, weights = result
    tolerance = 2e-8
    check_replay(abs(contrast(closest)) <= leakage + tolerance, True, "least favorable probabilities satisfy the leakage slab")
    per_arm = tuple(relative_entropy(float(p), q) for p, q in zip(profile, closest))
    check_replay(abs(max(per_arm) - radius) < tolerance, True, "per-arm bounds match the claimed robust rate")
    check_replay(abs(sum(w * d for w, d in zip(weights, per_arm)) - radius) < tolerance, True,
                 "the randomized design attains the claimed rate")
    maximum = max(mean_factor(tuple(map(float, vertex)), tuple(map(float, profile)), closest, weights)
                  for vertex in null_vertices(leakage, bounds))
    check_replay(abs(maximum - 1) < tolerance, True, "all vertices respect the randomized e-factor")


def exact_operating_policy(profile, leakage, bounds):
    radius, closest, weights = saddle(profile, leakage, bounds)
    verify_saddle(profile, leakage, bounds, (radius, closest, weights))
    precision = 10 ** 12
    p = tuple(Fraction(round(value * precision), precision) for value in profile)
    q = tuple(Fraction(round(value * precision), precision) for value in closest)
    w = tuple(Fraction(round(value * precision), precision) for value in weights)
    w = tuple(value / sum(w) for value in w)
    normalizer = max(1, *(mean_factor(vertex, p, q, w) for vertex in null_vertices(leakage, bounds)))
    factors = tuple(((1 - a) / (1 - b) / normalizer, a / b / normalizer) for a, b in zip(p, q))
    bound = max(sum(wi * ((1 - ri) * low + ri * high) for wi, ri, (low, high) in zip(w, vertex, factors))
                for vertex in null_vertices(leakage, bounds))
    check_replay(bound <= 1, True, "rounded policy is exactly safe at every null vertex")
    return radius, w, factors, bound


def audit_grid(plan, bounds):
    units = [Fraction(*value) for value in plan["certificate_grid"]]
    digest = EvidenceDigest()
    indistinguishable = 0
    for profile in product(units, repeat=len(CONTRAST)):
        for allowance in plan["grid_leakage"]:
            leakage = Fraction(*allowance)
            result = saddle(profile, leakage, bounds)
            verify_saddle(profile, leakage, bounds, result)
            indistinguishable += int(result[0] == 0)
            digest.record([list(map(fraction_pair, profile)), allowance, round(result[0], 10)])
    return {**digest.summary(), "zero_radius": indistinguishable}


def first_favorable_count(n, p, r, spending):
    if p == r:
        return n + 1
    positive = p / r
    negative = (1 - p) / (1 - r)
    low, high = 0, n + 1
    while low < high:
        middle = (low + high) // 2
        if positive ** middle * negative ** (n - middle) * spending >= 1:
            high = middle
        else:
            low = middle + 1
    return low


def exact_tail(n, probability, threshold):
    masses, denominator = binomial_masses(n, probability)
    return Fraction(sum(masses[threshold:]), denominator)


def exact_symmetric(plan, bounds):
    profile = tuple(Fraction(*value) for value in plan["synthetic_profile"])
    favorable = profile[0]
    output = []
    for entry in plan["leakage_levels"]:
        leakage = Fraction(*entry)
        result = saddle(profile, leakage, bounds)
        verify_saddle(profile, leakage, bounds, result)
        null = Fraction(1, 2) + leakage / 4
        rows = []
        for n in plan["budgets"]:
            epochs = []
            for epoch, spend in episode_levels(plan):
                cutoff = first_favorable_count(n, favorable, null, spend)
                naive = first_favorable_count(n, favorable, Fraction(1, 2), spend)
                false_alarm = exact_tail(n, null, cutoff)
                check_replay(false_alarm <= spend, True, "exact worst-null binomial tail respects its allowance")
                epochs.append({"epoch": epoch, "cutoff": cutoff, "power": fraction_pair(exact_tail(n, favorable, cutoff)),
                               "false_alarm": fraction_pair(false_alarm),
                               "zero_leakage_rule_false_alarm": fraction_pair(exact_tail(n, null, naive))})
            rows.append({"moves": n, "epochs": epochs})
        output.append({"leakage": entry, "radius": round(result[0], 13), "profiles_overlap": result[0] == 0, "fixed_budgets": rows})
    return output


def local_boundary_check(plan, bounds):
    profile = (Fraction(5, 8), Fraction(3, 8), Fraction(1, 8), Fraction(5, 8))
    curvature = 2 * sum(sqrt(p * (1 - p)) for p in profile) ** 2
    rows = []
    for entry in plan["local_gap_sizes"]:
        gap = Fraction(*entry)
        leakage = contrast(profile) - gap
        result = saddle(profile, leakage, bounds)
        verify_saddle(profile, leakage, bounds, result)
        rows.append({"gap": entry, "radius": round(result[0], 13), "ratio_to_quadratic_limit": round(result[0] * curvature / gap ** 2, 12)})
    first, last = rows[0]["ratio_to_quadratic_limit"], rows[-1]["ratio_to_quadratic_limit"]
    check_replay(abs(last - 1) < min(0.02, abs(first - 1)), True, "the local coefficient matches the independently predicted expansion")
    return rows


def evidence(reference_report):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(reference_report, plan["unknown_reference_sha256"])
    check_replay(source["study"], "unknown-reference", "pinned internal-reference baseline")
    check_replay(tuple(plan["contrast"]), CONTRAST, "registered live and sham contrast")
    bounds = tuple(Fraction(*value) for value in plan["probability_box"])
    return {"study": "imperfect-attribution", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "grid": audit_grid(plan, bounds), "symmetric": exact_symmetric(plan, bounds),
            "near_boundary": local_boundary_check(plan, bounds)}


def verify_imperfect_attribution(stored, reference_report):
    expected = read_json(canonical_json(evidence(reference_report)))
    check_replay(stored, expected, "imperfect causal attribution and exact risk")
    return expected["grid"]["cases"]

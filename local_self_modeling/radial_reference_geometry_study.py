"""Exact audits of tangent and intersecting restored-law families."""

import argparse
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .evidence import check_replay
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/radial-reference-geometry.json"
REPORT = ROOT / "results/radial-reference-geometry.json.gz"


def point(failed, radius, slope, order, parameter):
    horizontal = radius + parameter
    return failed[0] + horizontal, failed[1] + horizontal * (slope + parameter**order)


def mix(first, second, weight):
    return tuple((1 - weight) * x + weight * y for x, y in zip(first, second, strict=True))


def separation(first, second):
    return max(abs(x - y) for x, y in zip(first, second, strict=True))


def minimum_failure_posterior(failed, observed, rate):
    return rate * min(min(q / p, (1 - q) / (1 - p))
                      for q, p in zip(failed, observed, strict=True))


def controls_for_order(plan, failed, radius, limit, slope, order, beta):
    intervals = plan["grid_intervals"]
    grid = [k * limit / intervals for k in range(intervals + 1)]
    candidates = [point(failed, radius, slope, order, u) for u in grid]
    comparator = candidates[0]
    c_lower = min(radius / 2, radius**(order + 1) / (2**order * (1 + slope + limit**order)))
    output = []
    for n in plan["inverse_mixture_rates"]:
        rate = Fraction(1, n)
        parameter = radius * rate / (1 - rate)
        check_replay(0 <= parameter <= limit, True, "registered witness inside the restored family")
        witness = point(failed, radius, slope, order, parameter)
        mixture = mix(witness, failed, rate)
        check_replay(mixture[0], comparator[0], "first probe matches exactly")
        residual = separation(mixture, comparator)
        check_replay(residual, radius * parameter**order, "tangent residual")
        finite_points = candidates + [witness]
        grid_min = min(separation(mix(p, failed, rate), stable) for p in finite_points for stable in finite_points)
        analytic_lower = c_lower * rate**order

        horizon = n ** (2 * order)
        chi_square = max((x - y)**2 / (y * (1 - y)) for x, y in zip(mixture, comparator, strict=True))
        tv_squared_bound = horizon * chi_square / 2
        max_tv = Fraction(*plan["max_transcript_tv"])
        posterior = minimum_failure_posterior(failed, mixture, rate)
        output.append({
            "mixture_probability": str(rate), "horizon": horizon, "witness_parameter": str(parameter),
            "second_mode_residual": str(residual), "residual_over_power": str(residual / rate**order),
            "grid_minimum": str(grid_min), "analytic_lower": str(analytic_lower),
            "transcript_tv_squared_bound": str(tv_squared_bound),
            "false_risk_floor_at_registered_tv_bound": str(posterior * (1 - beta - max_tv)),
            "gates": {"bounded_grid_minimum": analytic_lower <= grid_min <= residual,
                      "positive_residual": residual > 0, "bounded_tv": tv_squared_bound <= max_tv**2},
        })
    return {"order": order, "controls": output}


def barycentric(vertices, target):
    first, second, third = vertices
    ax, ay = (u - v for u, v in zip(second, first, strict=True))
    bx, by = (u - v for u, v in zip(third, first, strict=True))
    rx, ry = (u - v for u, v in zip(target, first, strict=True))
    determinant = ax * by - ay * bx
    b = (rx * by - ry * bx) / determinant
    c = (ax * ry - ay * rx) / determinant
    return 1 - b - c, b, c


def hull_control(failed, radius, limit, slope, order, beta):
    vertices = [point(failed, radius, slope, order, u) for u in (Fraction(), limit / 2, limit)]
    centroid = tuple(sum(column) / 3 for column in zip(*vertices, strict=True))
    q_weights = barycentric(vertices, failed)
    rate = 1 / (2 * (1 + 3 * max(map(abs, q_weights))))
    smaller = mix(centroid, failed, rate)
    p_weights = barycentric(vertices, smaller)
    expected = [(1 - rate) / 3 + rate * w for w in q_weights]
    check_replay(list(p_weights), expected, "convex coordinates of the radial mixture")
    check_replay(tuple(sum(w * x for w, x in zip(p_weights, column, strict=True))
                       for column in zip(*vertices, strict=True)), smaller, "direct convex combination")
    posterior = minimum_failure_posterior(failed, smaller, rate)
    return {
        "vertices": [list(map(str, p)) for p in vertices], "outer_restored": list(map(str, centroid)),
        "masked_restored": list(map(str, smaller)), "masked_barycentric_weights": list(map(str, p_weights)),
        "failure_probability": str(rate), "false_risk_floor": str((1 - beta) * posterior),
        "gates": {"positive_interior_mixture": rate > 0 and min(p_weights) > 0, "positive_floor": posterior > 0},
    }


def generate(raw):
    plan = read_json(raw)
    failed = tuple(Fraction(*p) for p in plan["failed_vector"])
    radius, limit, slope, beta = [Fraction(*plan[key])
                                 for key in ("base_radius", "parameter_limit", "base_slope", "miss_limit")]
    results = [controls_for_order(plan, failed, radius, limit, slope, m, beta) for m in plan["orders"]]
    return {"protocol_sha256": sha256(raw).hexdigest(), "tangent_curves": results,
            "convex_hull": hull_control(failed, radius, limit, slope, plan["hull_order"], beta)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    data = generate(PLAN.read_bytes())
    if args.stage == "verify":
        check_replay(read_validation(args.output), data, "radial reference geometry replay")
    else:
        write_validation(args.output, data)
    for curve in data["tangent_curves"]:
        print(curve["order"], all(all(row["gates"].values()) for row in curve["controls"]))
    print(data["convex_hull"])


if __name__ == "__main__":
    main()

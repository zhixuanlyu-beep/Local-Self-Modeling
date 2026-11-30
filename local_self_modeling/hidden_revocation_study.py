"""Rebuild exact checks for certifying a state subject to hidden revocation."""

import argparse
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path

from .evidence import check_replay
from .validation import read_json, read_validation, write_validation

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/hidden-revocation.json"
REPORT = ROOT / "results/hidden-revocation.json.gz"


def reversed_mass(horizon, minimum, failed_prefix, failed, restored):
    # The numerator of each score mass has denominator 4**length.
    masses = {0: 1}
    yield 1
    for length in range(1, horizon + 1):
        positive = failed if length <= failed_prefix else restored
        updated = {}
        for score, mass in masses.items():
            above, below = score + 1, score - 1
            if length < minimum or above >= 0:
                updated[above] = updated.get(above, 0) + positive * mass
            if length < minimum or below >= 0:
                updated[below] = updated.get(below, 0) + (4 - positive) * mass
        masses = updated
        yield sum(masses.values())


def exact_risks(horizon, minimum, failed, restored):
    denominator = (horizon - minimum + 1) * 4**horizon
    to_common = [4 ** (horizon - tick) for tick in range(horizon + 1)]
    stable = sum(mass * to_common[tick] for tick, mass in enumerate(
        reversed_mass(horizon, minimum, 0, failed, restored)) if tick >= minimum)
    latent = [0] * (horizon + 1)
    revealed = 0
    for lag in range(1, horizon + 1):
        by_tick = reversed_mass(horizon, minimum, lag, failed, restored)
        for tick, mass in enumerate(by_tick):
            if tick < max(lag, minimum):
                continue
            weighted = mass * to_common[tick]
            latent[tick - lag + 1] += weighted
            if lag == 1:
                revealed += weighted
    return Fraction(stable, denominator), [Fraction(risk, denominator) for risk in latent[1:]], Fraction(revealed, denominator)


def full_history_risk(horizon, minimum, crash, failed, restored):
    # Ordinary accumulated score in physical order, without suffix rejection.
    masses = [1]  # indexed by the number of positive outcomes
    weighted_false = 0
    for tick in range(1, horizon + 1):
        p = failed if tick >= crash else restored
        updated = [0] * (tick + 1)
        for positives, mass in enumerate(masses):
            updated[positives + 1] += p * mass
            updated[positives] += (4 - p) * mass
        masses = updated
        if tick >= max(crash, minimum):
            weighted_false += sum(masses[(tick + 1) // 2:]) * 4 ** (horizon - tick)
    return Fraction(weighted_false, (horizon - minimum + 1) * 4**horizon)


def qualifies(prefix, minimum):
    # Directly test each suffix in the physical-order prefix.
    return all(sum(prefix[-length:]) >= 0 for length in range(minimum, len(prefix) + 1))


def exhaustive_risks(horizon, minimum, failed, restored):
    choices = horizon - minimum + 1
    stable = Fraction()
    revealed = Fraction()
    private = [Fraction()] * horizon
    for tick in range(minimum, horizon + 1):
        weight = 1 / Fraction(choices * 4**tick)
        for path in product((1, -1), repeat=tick):
            if not qualifies(path, minimum):
                continue
            prefix = [1]
            for outcome in path:
                prefix.append(prefix[-1] * (restored if outcome == 1 else 4 - restored))
            stable += prefix[-1] * weight
            suffix = 1
            for crash in range(tick, 0, -1):
                suffix *= failed if path[crash - 1] == 1 else 4 - failed
                value = prefix[crash - 1] * suffix * weight
                private[crash - 1] += value
                if crash == tick:
                    revealed += value
    return stable, private, revealed


def adaptive_risk(horizon, minimum, failed, restored):
    # On a trace with the secret check suppressed, the crash decision can
    # depend on the observed prefix. Pay for each possible hidden query equally.
    def one_step(prefix, value, positive):
        return (positive * value(prefix + (1,)) + (4 - positive) * value(prefix + (-1,))) / 4

    @cache
    def after_crash(prefix):
        value = Fraction(len(prefix) >= minimum and qualifies(prefix, minimum))
        if len(prefix) == horizon:
            return value
        return value + one_step(prefix, after_crash, failed)

    @cache
    def before_crash(prefix):
        if len(prefix) == horizon:
            return Fraction()
        switch = one_step(prefix, after_crash, failed)
        continue_restored = one_step(prefix, before_crash, restored)
        return max(switch, continue_restored)

    return before_crash(()) / (horizon - minimum + 1)


def geometric_bound(horizon, minimum, gamma):
    return min(Fraction(1), (minimum - 1 + sum(gamma**s for s in range(minimum, horizon + 1)))
               / (horizon - minimum + 1))


def generate(raw):
    plan = read_json(raw)
    failed, restored = [Fraction(*plan[f"{state}_positive"]) for state in ("failed", "restored")]
    check_replay((failed, restored), (Fraction(1, 4), Fraction(3, 4)), "registered symmetric Bernoulli pair")
    likelihood_floor = min(failed / restored, (1 - failed) / (1 - restored))
    failed, restored = int(4 * failed), int(4 * restored)
    beta = Fraction(*plan["miss_bound"])
    gamma = Fraction(*plan["affinity_upper_bound"])
    check_replay(gamma**2 >= Fraction(3, 4), True, "rational upper bound on the affinity")
    minimum = plan["minimum_suffix"]
    check_replay(gamma**minimum / (1 - gamma) <= beta, True, "stable power follows from registered minimum")
    rows = []
    for horizon in plan["horizons"]:
        stable, crash, revealed = exact_risks(horizon, minimum, failed, restored)
        bound = geometric_bound(horizon, minimum, gamma)
        midpoint = horizon // 2 + 1
        worst = max(crash)
        history = full_history_risk(horizon, minimum, midpoint, failed, restored)
        gates = {
            "stable_power": stable >= 1 - beta,
            "last_sample_lower_bound": worst >= likelihood_floor * stable / horizon,
            "private_time_upper_bound": worst <= bound,
            "revealed_time_lower_bound": revealed >= likelihood_floor * stable,
        }
        if horizon >= 128:
            gates["old_evidence_counterexample"] = history > Fraction(1, 3)
        rows.append({
            "horizon": horizon, "stable_power": str(stable), "worst_hidden_false": str(worst),
            "worst_hidden_false_times_horizon": str(worst * horizon),
            "worst_hidden_crash_times": [tick for tick, risk in enumerate(crash, 1) if risk == worst],
            "hidden_false_by_crash_time": list(map(str, crash)), "private_time_upper_bound": str(bound),
            "revealed_time_false": str(revealed), "midpoint_crash_full_history_false": str(history), "gates": gates,
        })

    control = plan["exhaustive_control"]
    short, short_min = control["horizon"], control["minimum_suffix"]
    short_dp = exact_risks(short, short_min, failed, restored)
    check_replay(short_dp, exhaustive_risks(short, short_min, failed, restored), "independent exhaustive paths")
    adaptive = adaptive_risk(short, short_min, failed, restored)
    check_replay(max(short_dp[1]) <= adaptive <= geometric_bound(short, short_min, gamma), True,
                 "short adaptive adversary bounds")
    return {
        "protocol_sha256": sha256(raw).hexdigest(), "horizons": rows,
        "short_control": {"horizon": short, "matched_exhaustive_comparisons": short + 2,
                          "worst_adaptive_false": str(adaptive), "worst_fixed_false": str(max(short_dp[1])),
                          "private_time_upper_bound": str(geometric_bound(short, short_min, gamma))},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    data = generate(PLAN.read_bytes())
    if args.stage == "verify":
        check_replay(read_validation(args.output), data, "hidden revocation replay")
    else:
        write_validation(args.output, data)
    for row in data["horizons"]:
        print(row["horizon"], row["gates"])
    print(data["short_control"])


if __name__ == "__main__":
    main()

"""Freeze and test feedback predictions on independently authored simulators."""

import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil, erfc, log, sqrt
from pathlib import Path
import sys

import numpy as np

from .attribution_route_revocation_study import allocation_weight
from .evidence import check_replay
from .validation import canonical_json, read_json, read_validation, write_validation


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "external-feedback.json"
POLICY_NAMES = ("feedback", "fixed_0", "fixed_1")
MODES = (0, 1)


def load_plants(plan, pc_gym_source):
    import gymnasium
    from gymnasium.envs.classic_control.cartpole import CartPoleEnv

    if gymnasium.__version__ != plan["cartpole"]["package_version"]:
        raise ValueError("Gymnasium version differs from the preregistration")
    if sha256(pc_gym_source.read_bytes()).hexdigest() != plan["four_tank"]["source_sha256"]:
        raise ValueError("PC-Gym model source differs from the preregistration")
    spec = spec_from_file_location("lsm_pinned_pc_gym_models", pc_gym_source)
    source = module_from_spec(spec)
    sys.modules[spec.name] = source
    spec.loader.exec_module(source)
    return {"cartpole": CartPoleEnv, "four_tank": source.four_tank}


def cartpole_receipt(plant, settings, mode, offset, command, nominal):
    env = plant()
    velocity = (2 * mode - 1) * settings["initial_velocity_magnitude"]
    base_state = (0, velocity, 0, 0)
    env.state = tuple(value + offset * scale for value, scale in zip(base_state, settings["offset_scales"]))
    if not nominal:
        env.force_mag *= settings["force_multiplier_weak"]
    for _ in range(settings["steps_per_probe"]):
        _, _, terminated, _, _ = env.step(command)
        if terminated:
            raise ValueError(f"CartPole terminated in mode {mode}, offset {offset}, command {command}, nominal {nominal}")
    return env.state[1]


def bounded_levels(levels):
    if not np.all((0 <= levels) & (levels <= 0.6)):
        raise ValueError(f"Four-tank probe left the registered domain: {tuple(levels)}")
    return levels


def tank_receipt(plant, settings, mode, offset, command, nominal, split):
    from scipy.integrate import solve_ivp

    tanks = plant(int_method="numpy")
    if not nominal:
        tanks.k1 *= settings["pump_gain_multiplier_weak"]
        tanks.k2 *= settings["pump_gain_multiplier_weak"]
    lower = settings["starting_lower_heights"]
    upper = settings["starting_upper_heights"][::1 - 2 * mode]
    levels = bounded_levels(np.asarray(lower + upper) + offset * np.asarray(settings["offset_scales"]))
    seconds = settings["seconds_per_probe"]

    def flow(levels):
        return tanks(bounded_levels(levels), command)

    if split == "calibration":
        result = solve_ivp(lambda _, levels: flow(levels), (0, seconds), levels, method="DOP853",
                           rtol=1e-10, atol=1e-12, t_eval=np.linspace(0, seconds, 121))
        if not result.success:
            raise ValueError(f"Four-tank calibration failed: {result.message}")
        bounded_levels(result.y.ravel())
        levels = result.y[:, -1]
    else:
        dt = 0.05
        for _ in range(round(seconds / dt)):
            first = flow(levels)
            second = flow(levels + 0.5 * dt * first)
            third = flow(levels + 0.5 * dt * second)
            fourth = flow(levels + dt * third)
            levels = bounded_levels(levels + (dt / 6) * (first + 2 * second + 2 * third + fourth))
    return max(levels[2:])


def receipt_probability(value, settings, randomization):
    gaussian = 0.5 * erfc((settings["threshold"] - value) / (sqrt(2) * settings["sensor_sigma"]))
    return (1 - randomization) * gaussian + randomization / 2


def probe_rows(name, plant, plan, split):
    settings = plan[name]
    rows = []
    for mode in MODES:
        actions = []
        for command in settings["commands"]:
            laws = []
            for nominal in (False, True):
                offsets = []
                for offset in plan[f"{split}_offsets"]:
                    if name == "cartpole":
                        value = cartpole_receipt(plant, settings, mode, offset, command, nominal)
                    else:
                        value = tank_receipt(plant, settings, mode, offset, command, nominal, split)
                    offsets.append(receipt_probability(value, settings, plan["receipt_randomization"]))
                laws.append(offsets)
            actions.append(laws)
        rows.append(actions)
    return np.asarray(rows)


def bits(probability):
    return np.stack((1 - probability, probability), axis=-1)


def kl_rates(probability):
    null = bits(probability[:, :, 0])
    nominal = bits(probability[:, :, 1])
    return np.sum(nominal * np.log(nominal / null), axis=-1)


def policy_rates(probability, policies):
    rates = kl_rates(probability)
    return {name: float(np.mean(rates[list(MODES), policy])) for name, policy in policies.items()}


def feedback_ratio(rates):
    fixed = max(rates["fixed_0"], rates["fixed_1"])
    return rates["feedback"] / fixed if fixed > 0 else None


def score_rows(probabilities, envelope, units):
    exact = units * np.log(bits(probabilities) / envelope)
    return np.floor(np.nextafter(exact, -np.inf)).astype(int)


def thresholds(plan):
    alpha = Fraction(*plan["lifetime_error"])
    for epoch in plan["epochs"]:
        spending = alpha * allocation_weight("dyadic", epoch - 1)
        yield epoch, ceil(plan["score_units_per_nat"] * log(1 / spending)), float(spending)


def sparse_lattice(scores, probabilities, steps):
    distribution = {0: 1.0}
    for _ in range(steps):
        updated = defaultdict(float)
        for total, mass in distribution.items():
            for score, probability in zip(scores, probabilities):
                updated[total + score] += mass * probability
        distribution = updated
    return distribution


def dense_step(distribution, scores, probabilities, low, spread):
    updated = np.zeros(len(distribution) + spread)
    for score, probability in zip(scores, probabilities):
        start = score - low
        updated[start:start + len(distribution)] += probability * distribution
    return updated


def deadlines(probabilities, scores, policy, plan, forecast=None):
    scores = scores[list(MODES), policy].ravel().tolist()
    probabilities = [0.5 * bits(probabilities[list(MODES), policy, law]).ravel() for law in (0, 1)]
    low, high = min(scores), max(scores)
    rows = {epoch: {"score_cutoff": cutoff, "spending": spending, "first_budget": None} for epoch, cutoff, spending in thresholds(plan)}
    if forecast is not None:
        for epoch, row in rows.items():
            row["at_frozen_budget"] = None
    distributions = [np.ones(1), np.ones(1)]
    numerical_audit = True
    for probes in range(1, plan["horizon"] + 1):
        distributions = [dense_step(row, scores, p, low, high - low) for row, p in zip(distributions, probabilities)]
        if probes == 8:
            for row, p in zip(distributions, probabilities):
                independent = sparse_lattice(scores, p, probes)
                expected = [independent.get(score, 0.0) for score in range(probes * low, probes * high + 1)]
                numerical_audit &= bool(np.allclose(row, expected, rtol=0, atol=2e-15))
        for epoch, row in rows.items():
            start = max(0, row["score_cutoff"] - probes * low)
            false_alarm, power = [float(np.sum(distribution[start:])) for distribution in distributions]
            stats = {"probes": probes, "power": power, "false_alarm": false_alarm}
            if row["first_budget"] is None and power >= 1 - Fraction(*plan["miss_probability"]):
                row["first_budget"] = stats
            if forecast is not None and forecast[str(epoch)]["first_budget"] is not None:
                if probes == forecast[str(epoch)]["first_budget"]["probes"]:
                    row["at_frozen_budget"] = stats
    return {"epochs": {str(key): row for key, row in rows.items()}, "lattice_checked": numerical_audit}


def round_report(value):
    if isinstance(value, dict):
        return {key: round_report(entry) for key, entry in value.items()}
    if isinstance(value, (tuple, list)):
        return [round_report(entry) for entry in value]
    if isinstance(value, float):
        return round(value, 13)
    return value


def calibration(plan, digest, plants):
    output = {}
    for name, plant in plants.items():
        try:
            rows = probe_rows(name, plant, plan, "calibration")
        except ValueError as error:
            output[name] = {"failure": str(error)}
            continue
        probabilities = np.mean(rows, axis=-1)
        upper = np.minimum(1, np.max(bits(rows[:, :, 0, :]), axis=-2) + plan["null_probability_margin"])
        scores = score_rows(probabilities[:, :, 1], upper, plan["score_units_per_nat"])
        policies = {"feedback": np.argmax(kl_rates(probabilities), axis=1).tolist(), "fixed_0": [0, 0], "fixed_1": [1, 1]}
        rates = policy_rates(probabilities, policies)
        output[name] = {
            "probes_per_row": len(plan["calibration_offsets"]), "probabilities": probabilities.tolist(),
            "null_envelope": upper.tolist(), "scores": scores.tolist(), "policies": policies,
            "rates": rates, "feedback_kl_ratio": feedback_ratio(rates),
            "forecasts": {key: deadlines(probabilities, scores, policy, plan) for key, policy in policies.items()},
        }
    return round_report({"study": "external-feedback-calibration", "plan_sha256": digest, "plants": output})


def assess_validation(plan, frozen, observed, rate_ratio, audit):
    criteria = plan["acceptance"]
    expected_ratio = frozen["feedback_kl_ratio"]
    improved_epochs = 0
    deadlines_close = True
    false_alarm_safe = True
    for epoch in map(str, plan["epochs"]):
        budgets = {}
        for policy in POLICY_NAMES:
            expected = frozen["forecasts"][policy]["epochs"][epoch]["first_budget"]
            record = observed[policy]["epochs"][epoch]
            actual = record["first_budget"]
            if actual is None or expected is None:
                deadlines_close = False
            else:
                budgets[policy] = actual["probes"]
                tolerance = max(criteria["absolute_deadline_slack"], ceil(criteria["relative_deadline_slack"] * expected["probes"]))
                deadlines_close &= abs(actual["probes"] - expected["probes"]) <= tolerance
            for stats in (actual, record["at_frozen_budget"]):
                if stats is not None:
                    false_alarm_safe &= stats["false_alarm"] <= record["spending"] * (1 + 1e-12)
        if len(budgets) == len(POLICY_NAMES):
            difference = min(budgets["fixed_0"], budgets["fixed_1"]) - budgets["feedback"]
            improved_epochs += difference >= criteria["minimum_deadline_improvement"]
    return {
        "feedback_uses_both_actions": len(set(frozen["policies"]["feedback"])) == 2,
        "kl_ratio_transfers": rate_ratio is not None and expected_ratio is not None
        and rate_ratio >= criteria["min_held_out_feedback_kl_ratio"]
        and abs(rate_ratio / expected_ratio - 1) <= criteria["max_relative_kl_ratio_error"],
        "deadlines_close": deadlines_close,
        "at_least_two_deadline_improvements": improved_epochs >= criteria["minimum_improved_epochs"],
        "improved_epochs": improved_epochs,
        "false_alarm_within_spending": false_alarm_safe,
        **audit,
    }


def validation(plan, digest, plants, frozen, frozen_sha):
    output = {}
    for name, plant in plants.items():
        reference = frozen["plants"][name]
        if "failure" in reference:
            output[name] = {"accepted": False, "failure": reference["failure"]}
            continue
        try:
            rows = probe_rows(name, plant, plan, "validation")
        except ValueError as error:
            output[name] = {"accepted": False, "failure": str(error)}
            continue
        probabilities = np.mean(rows, axis=-1)
        upper = np.asarray(reference["null_envelope"])
        scores = np.asarray(reference["scores"])
        policies = reference["policies"]
        observed = {key: deadlines(probabilities, scores, policy, plan, reference["forecasts"][key]["epochs"])
                    for key, policy in policies.items()}
        rates = policy_rates(probabilities, policies)
        ratio = feedback_ratio(rates)
        max_null_excess = float(np.max(bits(rows[:, :, 0, :]) - upper[:, :, None, :]))
        neutral = np.asarray(reference["probabilities"])[:, :, 1]
        neutral_upper = np.minimum(1, bits(neutral) + plan["null_probability_margin"])
        neutral_max = int(np.max(score_rows(neutral, neutral_upper, plan["score_units_per_nat"])))
        audit = {
            "all_held_out_null_rows_in_envelope": max_null_excess <= 0,
            "calibration_and_validation_lattices_checked": all(case["lattice_checked"] for case in [*observed.values(), *reference["forecasts"].values()]),
            "no_certification_if_laws_match": neutral_max <= 0 and all(cutoff > 0 for _, cutoff, _ in thresholds(plan)),
        }
        checks = assess_validation(plan, reference, observed, ratio, audit)
        accepted = all(value for value in checks.values() if isinstance(value, bool))
        output[name] = {"accepted": accepted, "checks": checks, "feedback_kl_ratio": ratio, "rates": rates,
                        "max_null_envelope_excess": max_null_excess, "neutral_score_max": neutral_max,
                        "probes_per_row": len(plan["validation_offsets"]), "probabilities": probabilities.tolist(),
                        "observed": observed}
    return round_report({"study": "external-feedback-validation", "plan_sha256": digest, "forecast_sha256": frozen_sha, "plants": output})


def best_precommitted_schedule(probabilities, scores, plan):
    scores_by_action = [scores[:, action, :].ravel().tolist() for action in MODES]
    masses_by_action = [0.5 * bits(probabilities[:, action, 1]).ravel() for action in MODES]
    low, high = int(np.min(scores)), int(np.max(scores))
    distributions = [np.ones(1)]
    results = {str(epoch): None for epoch in plan["epochs"]}
    for probes in range(1, plan["horizon"] + 1):
        # The distributions depend only on counts because resets make scores independent.
        distributions = [dense_step(row, scores_by_action[0], masses_by_action[0], low, high - low)
                         for row in distributions] + [dense_step(distributions[-1], scores_by_action[1],
                                                                masses_by_action[1], low, high - low)]
        for epoch, cutoff, _ in thresholds(plan):
            if results[str(epoch)] is None:
                start = max(0, cutoff - probes * low)
                powers = [float(np.sum(distribution[start:])) for distribution in distributions]
                second_command_count = int(np.argmax(powers))
                power = powers[second_command_count]
                if power >= 1 - Fraction(*plan["miss_probability"]):
                    results[str(epoch)] = {"probes": probes, "second_command_count": second_command_count, "power": power}
        if all(results.values()):
            break
    return results


def challenge(plan, frozen, report):
    output = {}
    for name, plant in report["plants"].items():
        if "probabilities" not in plant:
            output[name] = {"failure": plant["failure"]}
            continue
        probabilities = np.asarray(plant["probabilities"])
        scores = np.asarray(frozen["plants"][name]["scores"])
        output[name] = {"conditional_kl": kl_rates(probabilities).tolist(),
                        "best_precommitted_schedule": best_precommitted_schedule(probabilities, scores, plan)}
    return round_report({"study": "external-feedback-post-hoc-schedule-challenge", "plants": output})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify", "challenge"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    parser.add_argument("--forecast", type=Path, default=Path("results/external-feedback-forecast.json"))
    parser.add_argument("--report", type=Path, default=Path("results/external-feedback.json.gz"))
    parser.add_argument("--challenge-report", type=Path, default=Path("results/external-feedback-challenge.json"))
    args = parser.parse_args()
    plan_bytes = PLAN.read_bytes()
    plan, digest = read_json(plan_bytes), sha256(plan_bytes).hexdigest()
    plants = load_plants(plan, args.pc_gym_source)
    calibrated = calibration(plan, digest, plants)
    if args.stage == "calibrate":
        args.forecast.write_bytes(canonical_json(calibrated) + b"\n")
        return
    frozen_bytes = args.forecast.read_bytes()
    frozen = read_json(frozen_bytes)
    check_replay(frozen, calibrated, "locked forecasts match calibration-only replay")
    report = validation(plan, digest, plants, frozen, sha256(frozen_bytes).hexdigest())
    if args.stage == "verify":
        check_replay(read_validation(args.report), report, "held-out simulator replay")
        check_replay(read_json(args.challenge_report.read_bytes()), challenge(plan, frozen, report), "precommitted schedule replay")
    elif args.stage == "challenge":
        check_replay(read_validation(args.report), report, "held-out simulator replay before exploratory analysis")
        args.challenge_report.write_bytes(canonical_json(challenge(plan, frozen, report)) + b"\n")
    else:
        write_validation(args.report, report)
    for name, plant in report["plants"].items():
        print(f"{name}: {'passed' if plant['accepted'] else 'retained failure'}")


if __name__ == "__main__":
    main()

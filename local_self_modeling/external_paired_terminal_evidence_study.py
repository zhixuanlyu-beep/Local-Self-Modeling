"""Validate a terminal-state screen with a uniform composite power bound."""

import argparse
from fractions import Fraction
from hashlib import sha256
from math import log
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from .evidence import check_replay
from .external_curve_certification_study import summarize
from .external_feedback_study import load_plants, round_report
from .external_hidden_revocation_study import pinned
from .external_paired_readout_deadline_study import inspection_lower_bound, score_for_check
from .external_paired_readouts_study import joint_laws, pair, physical_laws, sample_records
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/external-paired-terminal-evidence.json"
CALIBRATION = ROOT / "results/external-paired-terminal-evidence-calibration.json"
REPORT = ROOT / "results/external-paired-terminal-evidence.json"


def terminal_probability(terminal, log_evidence, settings, plan):
    lower = settings["restored_rate_interval"][0]
    maximum_00 = (1 - lower)**2 + settings["covariance_bound"]
    log_probability = log(plan["terminal_error_budget"] / maximum_00) + log_evidence
    return np.where(terminal == 0, np.exp(np.minimum(0, log_probability)), 0)


def prefix_decisions(counts, times, terminal, settings, plan, multiplier):
    # The terminal flag is reserved for current-state evidence.
    history = counts.copy()
    history[np.arange(len(counts)), terminal] -= 1
    compatible, history_evidence = score_for_check(
        history, times - 1, settings, plan["mean_error_budget"], plan["history_lambda_times_sqrt_n"])
    _, soft_evidence = score_for_check(history, times - 1, settings, plan["mean_error_budget"], multiplier)
    accept_history = compatible & (history_evidence <= log(1 / plan["history_error_budget"]))
    return accept_history, terminal_probability(terminal, soft_evidence, settings, plan)


def compare(horizon, joint, seed, settings, plan, deadline, prior, multiplier):
    n = plan["repetitions"]
    times, counts, category = sample_records(horizon, joint, seed, n)
    terminal = category % 4
    fault = category >= 4
    shared_coin = np.random.default_rng(seed + 20000019).random(n)
    good, evidence = score_for_check(counts, times, settings, deadline["mean_error_budget"],
                                     deadline["lambda_times_sqrt_t"])
    old = good & (evidence <= log(1 / deadline["cross_moment_error_budget"]))
    history, probability = prefix_decisions(counts, times, terminal, settings, plan, multiplier)
    static = history & (shared_coin >= terminal_probability(terminal, 0, settings, plan))
    weighted = history & (shared_coin >= probability)
    better = int((static & ~weighted & fault).sum())
    worse = int((weighted & ~static & fault).sum())
    return {"old": summarize(old, fault, n, prior["interval_z"]),
            "static": summarize(static, fault, n, prior["interval_z"]),
            "weighted": summarize(weighted, fault, n, prior["interval_z"]),
            "paired_false": {"only_static": better, "only_weighted": worse,
                             "weighted_improvement_p": float(binomtest(better, better + worse, alternative="greater").pvalue)
                             if better + worse else 1.0}}


def joint_stresses(laws, settings, deadline):
    comparison = inspection_lower_bound(laws["protected_fault"], settings, deadline)
    lower = settings["restored_rate_interval"][0]
    covariance = settings["covariance_bound"]
    extreme = pair(lower, lower) + np.array([covariance, -covariance, -covariance, covariance])
    for name, law in (("lower_correlated", extreme), ("drift_correlated", np.array(comparison["null_pairs"]))):
        laws[name] = np.stack((law, np.zeros_like(law)))
    return laws


def adaptive_check(plan):
    control = plan["short_adaptive_control"]
    a, b = (Fraction(str(x)) for x in control["restored_rate_interval"])
    eta = Fraction(str(control["covariance_bound"]))
    paths = [((), Fraction(1))]
    checked = 0
    results = {}
    for t in range(1, control["horizon"] + 1):
        next_paths = []
        for before, weight in paths:
            rate = a if not before or before[-1] == 3 else b
            kappa = -eta if before and before[-1] == 0 else eta
            masses = ((1 - rate)**2 + kappa, rate * (1 - rate) - kappa,
                      rate * (1 - rate) - kappa, rate**2 + kappa)
            check_replay(sum(masses), Fraction(1), "adaptive row mass")
            for word, mass in enumerate(masses):
                next_paths.append(((*before, word), weight * mass))
        paths = next_paths
        if t < (control["horizon"] + 1) // 2:
            continue
        timestamps = np.full(len(paths), t, dtype=int)
        counts = np.array([[history.count(k) for k in range(4)] for history, _ in paths])
        endings = np.array([history[-1] for history, _ in paths])
        masses = np.array([float(p) for _, p in paths])
        check_replay(sum(p for _, p in paths), Fraction(1), "adaptive path mass")
        for multiplier in plan["terminal_lambda_candidates"]:
            eligible, probabilities = prefix_decisions(counts, timestamps, endings, control, plan, multiplier)
            power = float(np.sum(masses * eligible * (1 - probabilities)))
            check_replay(power >= 1 - total_error_budget(plan), True, "adaptive restored power")
            results[f"{t}/{multiplier}"] = power
            checked += len(paths)
    return {"decisions_checked": checked, "power": results}


def total_error_budget(plan):
    return sum(plan[key] for key in ("mean_error_budget", "history_error_budget", "terminal_error_budget"))


def assess(name, result, frozen, plan):
    primary = result["metrics"][str(plan["primary_horizon"])]
    protected = primary["protected_fault"]
    n = plan["repetitions"]
    errors = [abs(m[policy][event] - frozen["metrics"][h][key][policy][event]) / n
              for h, rows in result["metrics"].items() for key, m in rows.items()
              for policy in ("old", "static", "weighted") for event in ("false", "published")]
    longest = result["metrics"][str(max(plan["horizons"]))]["protected_fault"]["weighted"]["false_interval"][1]
    gates = {
        "restored_power": all(row[policy]["publication_interval"][0] >= plan["minimum_normal_power"]
                              for rows in result["metrics"].values() for key, row in rows.items()
                              if not key.endswith("_fault") for policy in ("old", "static", "weighted")),
        "main_horizon_risk": longest <= plan["maximum_main_horizon_risk"],
        "split_risk": primary["split_fault"]["weighted"]["false_interval"][0] >= plan["minimum_split_risk"],
        "prediction_accuracy": max(errors) <= plan["maximum_forecast_error"],
        "matched_marginal": result["matched_marginal_error"] <= plan["maximum_matched_marginal_error"],
    }
    if name == "cartpole":
        gains = protected["paired_false"]
        gates.update(
            primary_risk_reduction=(protected["old"]["false"] - protected["weighted"]["false"]) / n
            >= plan["minimum_cartpole_primary_reduction"],
            weighting_improves_on_static=(gains["only_static"] - gains["only_weighted"]) / n
            >= plan["minimum_cartpole_gain_over_static"] and gains["weighted_improvement_p"] <= plan["maximum_pairwise_test_p"])
    return gates, max(errors)


def split_run(plan, deadline, prior, source, contract, plants, split, frozen=None):
    design = {**prior, **plan}
    prepared = {}
    failures = {}
    for name, plant in plants.items():
        archived = None if frozen is None else frozen["plants"][name]
        if archived is not None and "failure" in archived:
            failures[name] = archived
            continue
        try:
            gains, rates, offsets = physical_laws(name, plant, source, contract, design, split, archived)
            laws = joint_laws(rates, offsets["middle"], prior["failure_probability"], prior["duplicate_probability"])
            settings = prior["plants"][name]
            prepared[name] = (gains, rates, offsets, joint_stresses(laws, settings, deadline))
        except ValueError as error:
            failures[name] = {"failure": str(error)}

    if frozen is None:
        if "cartpole" not in prepared:
            return {"plants": failures, "failure": "CartPole exponent calibration unavailable"}
        cart_law = prepared["cartpole"][3]["protected_fault"]
        trial = {str(scale): compare(plan["primary_horizon"], cart_law, plan["calibration_seed"],
                                     prior["plants"]["cartpole"], plan, deadline, prior, scale)["weighted"]["false"]
                 for scale in plan["terminal_lambda_candidates"]}
        multiplier = min(plan["terminal_lambda_candidates"], key=lambda value: (trial[str(value)], value))
    elif "failure" in frozen:
        return frozen
    else:
        multiplier = frozen["terminal_lambda_times_sqrt_n"]
        trial = None

    results = dict(failures)
    for index, (name, data) in enumerate(prepared.items()):
        gains, rates, offsets, laws = data
        settings = prior["plants"][name]
        clock = pinned(source["plants"][name]["clock_protocol"])["plants"][name]
        result = {
            "gains": gains, "rates": rates, "offset_rates": offsets,
            "matched_marginal_error": abs(rates["matched"] - float(laws["protected_fault"][:, 2:].sum())),
            "elapsed_cap_seconds_per_block_excluding_reset": 2 * clock["cap"] * clock["clock_seconds"],
            "metrics": {str(h): {
                key: compare(h, law, plan[f"{split}_seed"] + 1000 * index + 100 * k + j,
                             settings, plan, deadline, prior, multiplier)
                for j, (key, law) in enumerate(laws.items())}
                for k, h in enumerate(plan["horizons"])},
        }
        if frozen is not None:
            gates, deviation = assess(name, result, frozen["plants"][name], plan)
            result.update(gates=gates, accepted=all(gates.values()), largest_absolute_forecast_error=deviation)
        results[name] = result
    return {"terminal_lambda_times_sqrt_n": multiplier, "plants": results, "cartpole_calibration_search": trial}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--pc-gym-source", type=Path, required=True)
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    digest = sha256(raw).hexdigest()
    deadline = pinned(plan["deadline_protocol"])
    prior = pinned(deadline["prior_protocol"])
    source = pinned(prior["physical_source"])
    contract = pinned(source["plant_contract"])
    plants = load_plants(contract, args.pc_gym_source)

    if args.stage in ("calibrate", "verify"):
        calibration = round_report({"protocol_sha256": digest, "adaptive_short_control": adaptive_check(plan),
                                    **split_run(plan, deadline, prior, source, contract, plants, "calibration")})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, calibration)
            print(calibration.get("cartpole_calibration_search", calibration.get("failure")))
            return
    locked = CALIBRATION.read_bytes()
    frozen = read_json(locked)
    check_replay(frozen["protocol_sha256"], digest, "terminal-evidence protocol")
    if args.stage == "verify":
        check_replay(calibration, frozen, "terminal-evidence calibration")
    report = round_report({"calibration_sha256": sha256(locked).hexdigest(),
                           **split_run(plan, deadline, prior, source, contract, plants, "validation", frozen)})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "terminal-evidence holdout")
    else:
        write_frozen(REPORT, report)
    print({name: row.get("gates", row.get("failure")) for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()

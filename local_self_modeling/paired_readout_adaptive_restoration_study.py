"""Find and audit adaptive pure-restoration trajectories against fixed policies."""

import argparse
from fractions import Fraction
from hashlib import sha256
from math import ceil, floor, log, sqrt
from pathlib import Path

import numpy as np

from .evidence import check_replay
from .external_feedback_study import round_report
from .external_hidden_revocation_study import pinned
from .external_paired_readout_deadline_study import score_for_check
from .external_paired_terminal_evidence_study import terminal_probability
from .hardware_bearing_study import write_frozen
from .paired_readout_composite_power_study import two_point_law
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/paired-readout-adaptive-restoration.json"
CALIBRATION = ROOT / "results/paired-readout-adaptive-restoration-calibration.json"
REPORT = ROOT / "results/paired-readout-adaptive-restoration.json"


def count_states(n):
    index = np.arange(n + 1)
    lengths = n + 1 - index
    zero = np.repeat(index, lengths)
    both = np.arange(len(zero)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    return np.column_stack((zero, n - zero - both, both))


def children(counts, n):
    zero, _, both = counts.T
    discordant = zero * (n + 2) - zero * (zero - 1) // 2 + both
    return np.column_stack((discordant + n + 2 - zero, discordant, discordant + 1))


def finite_policy(row, protocol):
    q = np.array(row["operating_probability"])
    terminal_failure = np.array(row["terminal_failure_subprobability"])
    references = np.array(row["normal_probabilities"])
    weights = np.array(row["joint"]["multipliers"])
    active = weights > 0
    increments = np.log(references[active] / q)
    finals = np.log(weights[active, None] * references[active] / terminal_failure)
    final_coin = row["joint"]["rejection_coin_probability"]
    tail = protocol["support_tail_bound"]
    extrema = np.vstack((references, q))

    def rejection(counts, n):
        radius = sqrt(n * log(4 / tail) / 2)
        keep = np.ones(len(counts), dtype=bool)
        for z in (0, 2):
            left = floor(n * extrema[:, z].min() - radius)
            right = ceil(n * extrema[:, z].max() + radius)
            keep &= (counts[:, z] >= left) & (counts[:, z] <= right)
        history = counts @ increments.T
        mixture = np.exp(history[:, :, None] + finals).sum(axis=1)
        return (keep[:, None] & (mixture < 1)) * final_coin

    return rejection


def terminal_policy(settings, protocol, multiplier):
    def rejection(counts, n):
        zero, discordant, both = counts.T
        expanded = np.column_stack((zero, discordant, np.zeros(len(counts)), both))
        sizes = np.full(len(counts), n, dtype=int)
        mean_budget = protocol["mean_error_budget"]
        compatible, history = score_for_check(expanded, sizes, settings, mean_budget,
                                               protocol["history_lambda_times_sqrt_n"])
        _, weighted = score_for_check(expanded, sizes, settings, mean_budget, multiplier)
        rejects_all = ~compatible | (history > log(1 / protocol["history_error_budget"]))
        result = np.repeat(rejects_all[:, None], 3, axis=1).astype(float)
        result[:, 0] = np.where(rejects_all, 1, terminal_probability(0, weighted, settings, protocol))
        return result

    return rejection


def backward(horizon, kernels, rejection):
    first = (horizon + 1) // 2
    future = np.zeros((horizon + 1) * (horizon + 2) // 2)
    decisions = [None] * horizon
    for n in range(horizon - 1, -1, -1):
        counts = count_states(n)
        objective = future[children(counts, n)]
        if n + 1 >= first:
            objective += rejection(counts, n)
        values = objective @ kernels.T
        decisions[n] = values[:, 1] > values[:, 0]
        future = np.max(values, axis=1)
    return float(future[0] / (horizon - first + 1)), decisions


def forward(horizon, kernels, rejection, decisions=None):
    first = (horizon + 1) // 2
    size = horizon - first + 1
    distribution = np.ones(1)
    missed = 0.0
    for n in range(horizon):
        counts = count_states(n)
        kernel = kernels[decisions[n].astype(int)] if decisions is not None else kernels[0]
        flow = distribution[:, None] * kernel
        if n + 1 >= first:
            missed += (flow * rejection(counts, n)).sum() / size
        index = children(counts, n)
        length = (n + 2) * (n + 3) // 2
        distribution = np.bincount(index.ravel(), weights=flow.ravel(), minlength=length)
    check_replay(bool(abs(distribution.sum() - 1) < 1e-12), True, "forward normal mass preserved")
    return float(missed)


def signature(decisions):
    digest = sha256()
    for choices in decisions:
        digest.update(np.packbits(choices).tobytes())
    return digest.hexdigest()


def check_short(tolerance):
    kernels = [(Fraction(3, 8), Fraction(1, 4), Fraction(3, 8)),
               (Fraction(1, 8), Fraction(1, 4), Fraction(5, 8))]
    horizon = 4

    def exhaustive(prefix):
        if len(prefix) == horizon:
            return Fraction()
        return max(sum(p * (exhaustive((*prefix, symbol))
                            + int(bool(prefix) and prefix.count(2) % 2 == 1 and symbol == 0))
                       for symbol, p in enumerate(law)) for law in kernels)

    def rejection(counts, n):
        result = np.zeros((len(counts), 3))
        result[:, 0] = counts[:, 2] % 2
        return result

    laws = np.array(kernels, dtype=float)
    exact = exhaustive(()) / 3
    computed, decisions = backward(horizon, laws, rejection)
    direct = forward(horizon, laws, rejection, decisions)
    check_replay(abs(computed - float(exact)) < tolerance and abs(computed - direct) < tolerance,
                 True, "compressed adaptive maximum matches exact ordered recursion")
    return {"exact_worst_miss": str(exact), "forward_miss": direct,
            "horizon": horizon, "inspection_times": [2, 3, 4]}


def inspect(plan, inputs, row, frozen_selectors=None):
    horizon = plan["horizon"]
    band = plan["rate_band"]
    eta = plan["conditional_covariance"]
    name = plan["plant"]
    settings = inputs["physical_contract"]["plants"][name]
    a, b = settings["restored_rate_interval"]
    check_replay(a <= band[0] < band[1] <= b and band[1] - band[0] <= settings["drift_bound"] + 1e-12,
                 True, "adaptive rate band lies inside the contract")
    check_replay(0 <= eta <= min(settings["covariance_bound"], *(p * (1 - p) for p in band)),
                 True, "legal endpoint covariance")
    kernels = np.array([two_point_law(p, band, eta) for p in band])
    operating = row["operating_probability"]
    iid = two_point_law(operating[2] + operating[1] / 2 + plan["comparison_mean_offset"], band, eta)
    control = {
        "finite_grid": finite_policy(row, inputs["finite_protocol"]),
        "terminal_weighted": terminal_policy(settings, inputs["terminal_protocol"],
                                             inputs["terminal_training"]["terminal_lambda_times_sqrt_n"]),
    }
    reports, selectors = {}, {}
    for label, rejection in control.items():
        optimum, choices = backward(horizon, kernels, rejection)
        replay = forward(horizon, kernels, rejection, choices)
        check_replay(abs(optimum - replay) < plan["numerical_tolerance"],
                     True, "independent forward transport reproduces the adaptive worst case")
        selectors[label] = choices
        power = {
            "iid_shifted": 1 - forward(horizon, np.array([iid]), rejection),
            "always_low_rate": 1 - forward(horizon, kernels[:1], rejection),
            "always_high_rate": 1 - forward(horizon, kernels[1:], rejection),
            "adaptive_optimum": 1 - optimum,
        }
        if frozen_selectors is not None:
            reproduced = 1 - forward(horizon, kernels, rejection, frozen_selectors[label])
            check_replay(power["adaptive_optimum"] <= reproduced + plan["numerical_tolerance"],
                         True, "worst holdout schedule dominates frozen selector")
            power["frozen_calibration_selector"] = reproduced
        reports[label] = {"power": power, "selector_sha256": signature(choices),
                          "forward_backward_difference": abs(optimum - replay),
                          "high_endpoint_choice_count_by_depth": [int(level.sum()) for level in choices]}
    return reports, selectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    digest = sha256(raw).hexdigest()
    plan = read_json(raw)
    inputs = {name: pinned(value) for name, value in plan["inputs"].items()}
    calibration, selectors = inspect(plan, inputs, inputs["finite_training"]["cartpole"])
    training = round_report({"protocol_sha256": digest, "short_control": check_short(plan["numerical_tolerance"]),
                             "policies": calibration})
    if args.stage == "calibrate":
        write_frozen(CALIBRATION, training)
        print({name: row["power"] for name, row in calibration.items()})
        return
    raw_frozen = CALIBRATION.read_bytes()
    check_replay(training, read_json(raw_frozen), "frozen adaptive calibration selectors")
    held, _ = inspect(plan, inputs, inputs["finite_validation"]["cartpole"], selectors)
    gates = {
        "finite_policy_fails_under_frozen_adaptation":
            held["finite_grid"]["power"]["frozen_calibration_selector"] <= plan["maximum_finite_rule_adaptive_power"],
        "composite_policy_retains_guarantee":
            held["terminal_weighted"]["power"]["adaptive_optimum"] >= plan["guaranteed_power"] - plan["numerical_tolerance"],
    }
    report = round_report({"calibration_sha256": sha256(raw_frozen).hexdigest(),
                           "policies": held, "gates": gates})
    if args.stage == "verify":
        check_replay(report, read_json(REPORT.read_bytes()), "adaptive holdout replay")
    else:
        write_frozen(REPORT, report)
    print(gates, {name: row["power"] for name, row in held.items()})


if __name__ == "__main__":
    main()

"""Compute finite current-issuance risks from fixed paired observation laws."""

import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import prod
from pathlib import Path

import numpy as np
from scipy.special import betainc
from scipy.stats import binom

from .evidence import check_replay
from .external_feedback_study import round_report
from .external_hidden_revocation_study import pinned
from .hardware_bearing_study import write_frozen
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/paired-readout-information-frontier.json"
CALIBRATION = ROOT / "results/paired-readout-information-frontier-calibration.json"
REPORT = ROOT / "results/paired-readout-information-frontier.json"
VIEWS = ("all", "history", "terminal")


def compress(pair_law):
    return np.array((pair_law[0], pair_law[1] + pair_law[2], pair_law[3]), dtype=float)


def exact_short(horizon, restored, operating, terminal_failure, power, view):
    """Enumerate ordered paths and use exact arithmetic in a separate ranking."""
    atoms = defaultdict(lambda: [Fraction(), Fraction()])
    time_count = horizon - (horizon + 1) // 2 + 1
    for time in range((horizon + 1) // 2, horizon + 1):
        for history in product(range(4), repeat=time - 1):
            healthy_prefix = prod(restored[z] for z in history) / Fraction(time_count)
            failed_prefix = prod(operating[z] for z in history) / Fraction(time_count)
            for last in range(4):
                key = {"all": (time, history, last), "history": (time, history), "terminal": (time, last)}[view]
                atom = atoms[key]
                atom[0] += healthy_prefix * restored[last]
                atom[1] += failed_prefix * terminal_failure[last]
    needed = power
    false = Fraction()
    for healthy, failed in sorted(atoms.values(), key=lambda mass: mass[1] / mass[0]):
        accepted = min(needed, healthy)
        false += accepted * failed / healthy
        needed -= accepted
        if needed == 0:
            break
    return false, len(atoms)


def binomial_tail(p, count, boundary, upper):
    """Evaluate through beta-function identities, including degenerate lengths."""
    out = np.zeros(count.shape)
    if upper:
        out[boundary <= 0] = 1
        interior = (boundary > 0) & (boundary <= count)
        k, m = boundary[interior], count[interior]
        out[interior] = betainc(k, m - k + 1, p)
    else:
        out[boundary >= count] = 1
        interior = (boundary >= 0) & (boundary < count)
        k, m = boundary[interior], count[interior]
        out[interior] = betainc(m - k, k + 1, 1 - p)
    return out


class LikelihoodTails:
    def __init__(self, horizon, restored, operating, terminal_failure, view):
        if view == "terminal":
            prefixes = np.array([0])
        else:
            prefixes = np.arange((horizon + 1) // 2 - 1, horizon)
        n = np.repeat(prefixes, prefixes + 1)
        zero = np.arange(len(n)) - np.repeat(np.cumsum(prefixes + 1) - prefixes - 1, prefixes + 1)
        self.remaining = n - zero
        ro, qo = compress(restored), compress(operating)
        increment = np.log(ro / qo)
        self.base = n * increment[1] + zero * (increment[0] - increment[1])
        self.step = increment[2] - increment[1]
        self.healthy_weights = binom.pmf(zero, n, ro[0]) / len(prefixes)
        self.fault_weights = binom.pmf(zero, n, qo[0]) / len(prefixes)
        self.conditional = ro[2] / (1 - ro[0]), qo[2] / (1 - qo[0])
        if view == "history":
            self.last_power, self.last_joint = np.ones(1), np.array([sum(terminal_failure)])
        else:
            self.last_power = ro
            self.last_joint = compress(terminal_failure)
        self.last_score = np.log(self.last_power / self.last_joint)
        self.bound = 1 + (int(max(prefixes)) * max(abs(increment)) + max(abs(self.last_score)))

    def probabilities(self, threshold):
        power = false = 0.0
        for final, weight_power, weight_false in zip(self.last_score, self.last_power, self.last_joint, strict=True):
            base = self.base + final
            if not self.step:
                eligible = base >= threshold
                a = np.sum(self.healthy_weights[eligible])
                b = np.sum(self.fault_weights[eligible])
            else:
                quotient = np.clip((threshold - base) / self.step, -2, self.remaining + 2)
                upper = self.step > 0
                if upper:
                    k = np.ceil(quotient).astype(int)
                    k = np.where(base + self.step * (k - 1) >= threshold, k - 1, k)
                    k = np.where(base + self.step * k < threshold, k + 1, k)
                else:
                    k = np.floor(quotient).astype(int)
                    k = np.where(base + self.step * (k + 1) >= threshold, k + 1, k)
                    k = np.where(base + self.step * k < threshold, k - 1, k)
                # Elementwise summation keeps the result independent of threaded BLAS.
                a = np.sum(self.healthy_weights * binomial_tail(self.conditional[0], self.remaining, k, upper))
                b = np.sum(self.fault_weights * binomial_tail(self.conditional[1], self.remaining, k, upper))
            power += weight_power * a
            false += weight_false * b
        return float(power), float(false)


def frontier(horizon, restored, operating, terminal_failure, target, view, steps=50):
    tails = LikelihoodTails(horizon, restored, operating, terminal_failure, view)
    low, high = -tails.bound, tails.bound
    power_lo, false_lo = 1.0, float(sum(terminal_failure))
    power_hi = false_hi = 0.0
    lower = 0.0
    for _ in range(steps):
        threshold = (low + high) / 2
        power, false = tails.probabilities(threshold)
        lower = max(lower, false + np.exp(-threshold) * (target - power))
        if power >= target:
            low, power_lo, false_lo = threshold, power, false
        else:
            high, power_hi, false_hi = threshold, power, false
    mixing = (target - power_hi) / (power_lo - power_hi)
    upper = false_hi + mixing * (false_lo - false_hi)
    # Archive a float guard on both sides, with a separate rational-path check.
    guard = 2e-11
    return {"lower": float(max(0, lower - guard)), "upper": float(upper + guard),
            "acceptance_low_threshold": power_lo, "acceptance_high_threshold": power_hi,
            "low_threshold_mixing_probability": mixing,
            "thresholds": [float(low), float(high)]}


def check_short(plan):
    source = plan["short_exact_control"]
    power = Fraction(*source["power_requirement"])
    inputs = [[Fraction(*p) for p in source[key]] for key in ("restored", "operating", "failure_joint")]
    float_inputs = [[float(p) for p in law] for law in inputs]
    report = {}
    for view in VIEWS:
        exact, count = exact_short(source["horizon"], *inputs, power, view)
        computed = frontier(source["horizon"], *float_inputs, float(power), view)
        check_replay(computed["lower"] <= float(exact) <= computed["upper"], True, "rational ordered frontier")
        check_replay(computed["upper"] - computed["lower"] <= plan["maximum_reported_bracket_width"],
                     True, "short frontier bracket")
        report[view] = {"exact": str(exact), "atom_count": count, "float_bracket": computed}
    return report


def read_source(plan, split):
    return pinned(plan["inputs"][split])["plants"]


def risks(plan, source, training=None, operational_repetitions=None):
    power = float(Fraction(*plan["power_requirement"]))
    failure = float(Fraction(*plan["failure_probability"]))
    comparison = {}
    for name, plant in source.items():
        info = plant["information_control"]
        restored = np.array(info["null_pairs"])
        operating = np.array(info["protected_pairs"])
        restored /= restored.sum()
        operating /= operating.sum()
        q = plant["rates"]["failed"]
        fault = failure * np.array([(1 - q)**2, (1 - q) * q, (1 - q) * q, q**2])
        check_replay(bool(np.all(fault <= operating) and np.all(fault > 0)), True, "terminal false subprobability")
        check_replay(all(abs(law[1] - law[2]) < 1e-15 for law in (restored, operating, fault)),
                     True, "discordant outcomes can be merged")
        terminal = frontier(1, restored, operating, fault, power, "terminal")
        horizons = {str(h): {**{view: frontier(h, restored, operating, fault, power, view) for view in VIEWS[:2]},
                             "terminal": terminal}
                    for h in plan["horizons"]}
        output = {"frontiers": horizons, "restored": restored.tolist(), "operating": operating.tolist(),
                  "terminal_failure": fault.tolist()}
        if training is not None:
            reference = training[name]["frontiers"]
            deviations = [abs(out["upper"] - reference[h][view]["upper"])
                          for h, data in horizons.items() for view, out in data.items()]
            gates = {
                "reported_brackets": all(out["upper"] - out["lower"] <= plan["maximum_reported_bracket_width"]
                                         for row in horizons.values() for out in row.values()),
                "information_monotonicity": all(row["all"]["upper"] <= min(row["history"]["lower"], row["terminal"]["lower"])
                                                + 1e-9 for row in horizons.values()),
                "earlier_kl_lower_bound": all(row["all"]["lower"] + 1e-9 >= info["horizons"][h]["false_at_issuance_lower"]
                                              for h, row in horizons.items() if h in info["horizons"]),
                "forecast_accuracy": max(deviations) <= plan["maximum_forecast_error"],
            }
            if name == "cartpole":
                h = str(plan["primary_horizon"])
                row = horizons[h]
                operational = plant["evaluation"][h]["protected_fault"]["envelope"]["false"] / operational_repetitions
                gains = min(row["history"]["lower"], row["terminal"]["lower"]) - row["all"]["upper"]
                gates["joint_information_gain"] = gains >= plan["minimum_cartpole_joint_gain"]
                gates["operational_gap"] = operational - row["all"]["upper"] >= plan["minimum_cartpole_operational_gap"]
                output.update(operational_risk=operational, joint_information_gain=gains)
            output.update(gates=gates, accepted=all(gates.values()), largest_absolute_forecast_error=max(deviations))
        comparison[name] = output
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    digest = sha256(raw).hexdigest()
    plan = read_json(raw)
    if args.stage in ("calibrate", "verify"):
        computed = round_report({"protocol_sha256": digest, "short_exact": check_short(plan),
                                 "plants": risks(plan, read_source(plan, "calibration"))})
        if args.stage == "calibrate":
            write_frozen(CALIBRATION, computed)
            print({name: row["frontiers"][str(plan["primary_horizon"])]["all"]["upper"]
                   for name, row in computed["plants"].items()})
            return
    locked = CALIBRATION.read_bytes()
    frozen = read_json(locked)
    check_replay(frozen["protocol_sha256"], digest, "frontier protocol")
    if args.stage == "verify":
        check_replay(computed, frozen, "frontier calibration")
    prior_raw = (ROOT / "experiments/external-paired-readout-deadline.json").read_bytes()
    check_replay(sha256(prior_raw).hexdigest(), pinned(plan["inputs"]["calibration"])["protocol_sha256"],
                 "prior deadline protocol")
    report = round_report({"calibration_sha256": sha256(locked).hexdigest(),
                           "plants": risks(plan, read_source(plan, "validation"), frozen["plants"],
                                           read_json(prior_raw)["repetitions"])})
    if args.stage == "verify":
        check_replay(read_json(REPORT.read_bytes()), report, "frontier holdout")
    else:
        write_frozen(REPORT, report)
    print({name: row["gates"] for name, row in report["plants"].items()})


if __name__ == "__main__":
    main()

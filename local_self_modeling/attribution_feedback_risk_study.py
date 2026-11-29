"""Measure how observation-guided commands change the worst calibration delay."""

from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path

from .attribution_blind_coverage_study import CLEAN
from .attribution_coverage_study import MOVES
from .attribution_live_coverage_study import walk
from .attribution_memory_study import WORLDS
from .attribution_robust_risk_study import domain_census, envelope, validate_witness, worst_command
from .attribution_uncertain_coverage_study import survey_path
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "attribution-feedback-risk.json"
CONTROL = ((1, 0), (0, 2), (0, 2))
STAR_WITNESS = (((0,), (1, 2)), ((0, 1), (1,)), ((0, 2), (2,)))


def feedback_layer(rows, previous, denominator):
    return tuple(min((worst_command(outcomes, previous, denominator) for outcomes in choices), default=0)
                 for choices in rows)


def minimizing_command(choices, previous, denominator):
    if not choices:
        return ()
    selected = min(choices, key=lambda outcomes: worst_command(outcomes, previous, denominator))
    return (selected,)


def replay_feedback(row, denominator):
    if row["routing"] == STAR_WITNESS and row["moves"] > 0:
        # One forced departure, then two consecutive successes to come back and reach the other leaf.
        steps = row["moves"] - 1
        far, near = 1, 1
        for _ in range(steps):
            far, near = (denominator - 1) * far + near, (denominator - 1) * far
        check_replay(Fraction(*row["probability"]), Fraction(far, denominator ** steps),
                     "the star witness matches a separate two-success calculation after departure")
    return validate_witness(row, denominator, step=feedback_layer, select=minimizing_command, command_count=1)


def binary_control():
    """One fixed routing, with the entry masked except for a binary sensor."""
    size = len(CONTROL)
    words = tuple(product(MOVES, repeat=2))
    successes = [tuple(word for word in words if len(set(walk(CONTROL, word, entry))) == size)
                 for entry in range(size)]
    check_replay([len(options) for options in successes], [1] * size, "each physical entry needs one particular word")
    check_replay(len({options[0] for options in successes}), size, "blind randomized probability cannot be shared across entries")
    blind_words = tuple(options[0] for options in successes)
    blind_counts = [sum(len(set(walk(CONTROL, word, entry))) == size for word in blind_words) for entry in range(size)]
    check_replay(blind_counts, [1] * size, "uniform choice across the necessary words attains the averaging bound")

    physical_rows = tuple(tuple((after,) for after in row) for row in CONTROL)
    clean = (CLEAN,) * size
    mask_certificate = EvidenceDigest()
    for word, old in product(words, WORLDS):
        reference = None
        for entry in range(size):
            path = walk(CONTROL, word, entry)
            replay = survey_path(physical_rows, clean, word, path, old)
            if reference is None:
                reference = replay
            check_replay(replay, reference, "calibration cannot infer the entry from normal physical samples")
            mask_certificate.record([entry, old, word, path, replay])

    bit_runs = []
    for entry in range(size):
        initial_bit = int(entry == 1)
        middle = CONTROL[entry][initial_bit]
        middle_bit = int(middle == 1)
        command = int(not initial_bit and middle_bit)
        path = walk(CONTROL, (initial_bit, command), entry)
        check_replay(set(path), set(range(size)), "binary feedback suffices without seeing the source name")
        bit_runs.append({"entry": entry, "observed_bits": (initial_bit, middle_bit),
                         "commands": (initial_bit, command), "path": path})
    return {"routing": CONTROL, "move_budget": 2, "blind_risk": (2, 3), "blind_words": blind_words,
            "masked_calibrations": mask_certificate.summary(), "binary_risk": (0, 1), "binary_replays": bit_runs}


def compare_risks(feedback, fair):
    check_replay(feedback["floor"], tuple(fair["floor"]), "the information intervention preserves the probability floor")
    for new, old in zip(feedback["horizons"], fair["horizons"]):
        check_replay(new["moves"], old["moves"], "same stopping horizon")
        check_replay(Fraction(*new["probability"]) <= Fraction(*old["probability"]), True,
                     "fair commands are also available to a controller with feedback")
    for new, old in zip(feedback["thresholds"], fair["thresholds"]):
        check_replay(new["risk_limit"], tuple(old["risk_limit"]), "same permitted noncoverage probability")
        check_replay(new["first_budget"]["moves"] <= old["first_budget"]["moves"], True, "feedback improves or preserves the deadline")


def evidence(robust_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(robust_path, plan["attribution_robust_risk_sha256"])
    check_replay(source["study"], "attribution-robust-risk", "pinned fair-command baseline")
    baseline = [{"tables": row["labelled_tables"], "almost_sure_tables": row["strong_labelled_tables"]}
                for row in source["census"]["by_size"]]
    denominators = [denominator for numerator, denominator in plan["probability_floors"] if numerator == 1]
    check_replay(len(denominators), len(plan["probability_floors"]), "integer-scaled probability floors")
    grid, hubs, reference = domain_census(plan["selector_sizes"], denominators, baseline, step=feedback_layer)
    check_replay(grid, source["census"], "the feedback comparison changes no eligible routing or starting mode")
    results = []
    for denominator, fair in zip(denominators, source["robust_risk"]):
        result = envelope(hubs, denominator, plan["horizons"], plan["risk_levels"], reference[denominator],
                          step=feedback_layer, replay=replay_feedback, command_count=1)
        compare_risks(result, fair)
        result["fair_budgets"] = [threshold["first_budget"]["moves"] for threshold in fair["thresholds"]]
        results.append(result)
    return {"study": "attribution-feedback-risk", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "census": grid, "feedback_risk": results, "binary_control": binary_control()}


def verify_attribution_feedback_risk(stored, robust_path):
    expected = read_json(canonical_json(evidence(robust_path)))
    check_replay(stored, expected, "feedback-guided calibration and binary observation control")
    return sum(row["labelled_tables"] for row in expected["census"]["by_size"])

import unittest
from itertools import product

from local_self_modeling.evidence import check_replay, read_report
from local_self_modeling.evidence_ablation import (
    REPORT, evidence, optimize, reset_multiplicity, suffix_frontier, trace_scores,
)
from local_self_modeling.physical_evidence_audit import inputs


def replay(codes, labels, machine, initial=0, skip=None):
    """Scalar simulation: a missing event is never delivered."""
    state = initial
    score = 0
    for i, (code, goal) in enumerate(zip(codes, labels, strict=True)):
        if i != skip:
            j = 2 * code + state
            score += machine["emit"][j] == goal
            state = machine["next"][j]
    return score


def objectives(codes, labels, machine):
    full = [replay(codes, labels, machine, s) for s in (0, 1)]
    worst = [min(replay(codes, labels, machine, s, i) for i in range(len(codes)))
             for s in (0, 1)]
    return dict(reset=full[0], unknown=min(full), drop=worst[0], unknown_drop=min(worst))


class EvidenceAblationTests(unittest.TestCase):
    def test_full_replay_and_certificates(self):
        actual = evidence()
        check_replay(read_report(REPORT), actual, "replay")
        _, frozen, report = inputs()
        a, b = report["meter_onsets"]
        truth = [2 * (t >= a) + (t >= b) for t in frozen["seconds"]]
        expected = {
            "local": (204, 203, 202, 202),
            "global_residual": (194, 188, 179, 179),
            "trial_clock": (193, 193, 192, 192),
        }
        for name, row in actual["methods"].items():
            codes = [2 * x + y for x, y in frozen["flags"][name]]
            for mode, score in zip(("reset", "unknown", "drop", "unknown_drop"),
                                   expected[name], strict=True):
                machine = row["two_state"][mode]
                self.assertEqual(machine["correct"], score)
                self.assertEqual(objectives(codes, truth, machine)[mode], score)
            if name == "global_residual":
                parity = 0
                count = 0
                for c, y in zip(codes, truth, strict=True):
                    count += (2 if c == 3 and not parity else c) == y
                    parity ^= c == 0
                self.assertEqual(count, 194)
                self.assertEqual(row["optimal_reset_tables"], 64)
                self.assertEqual(row["fixed_reset_solution"]["both_starts"], [194, 85])
                self.assertEqual(row["fixed_reset_solution"]["deletion_histogram_start_zero"]["84"], 55)
                self.assertEqual(row["suffix_width_correct_contexts"][4:6],
                                 [[5, 192, 36], [6, 194, 46]])

    def test_exhaustive_small_machines(self):
        # All 4,096 tables over two observed symbols, including output choices
        # absent from the labels. No pruning or optimized deletion evaluation.
        for codes, labels in [([0], [2]), ([0, 1, 0, 1, 0, 0], [2, 3, 0, 2, 1, 0])]:
            exact = {"reset": 0, "unknown": 0, "drop": 0, "unknown_drop": 0}
            multiplicity = 0
            for nxt in product(range(2), repeat=4):
                for out in product(range(4), repeat=4):
                    machine = {"next": nxt, "emit": out}
                    scores = objectives(codes, labels, machine)
                    if scores["reset"] > exact["reset"]:
                        multiplicity = 0
                    multiplicity += scores["reset"] >= exact["reset"]
                    for k, score in scores.items():
                        exact[k] = max(exact[k], score)
            found = optimize(codes, labels)
            self.assertEqual({k: v["correct"] for k, v in found.items()}, exact)
            # Two omitted symbols allow four extra rows, each with 8 choices.
            self.assertEqual(reset_multiplicity(codes, labels),
                             (exact["reset"], multiplicity * 8**4))

    def test_skip_is_not_just_removing_a_score(self):
        # A toggle emits 0,1,0 on the full trace; skipping event zero makes
        # the two remaining predictions wrong even though all three were right.
        self.assertEqual(trace_scores([0, 0, 0], [0, 1, 0], [1, 0], [0, 1]),
                         ([3, 0], [[0, 1, 2], [2, 1, 0]]))

    def test_padding_does_not_reveal_elapsed_time_on_constant_input(self):
        self.assertEqual(suffix_frontier([3] * 6, [0, 0, 1, 1, 2, 2]), [[1, 2, 1]])

    def test_reject_mismatched_or_empty_input(self):
        for x, y in [([], []), ([0, 1], [2])]:
            with self.assertRaises(ValueError):
                optimize(x, y)

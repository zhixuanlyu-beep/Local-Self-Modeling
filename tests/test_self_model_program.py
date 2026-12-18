import json
from fractions import Fraction
from itertools import product
from pathlib import Path
from unittest import TestCase

from local_self_modeling import autonomous_composition as composition
from local_self_modeling import cross_mechanism_holdout as holdout
from local_self_modeling import self_model_frontier as frontier
from local_self_modeling.causal_self_model import reference
from local_self_modeling.composition_delivery_feedback import game
from local_self_modeling.irreversible_certification import (
    certificate, check, deadline_example, one_shot,
)
from local_self_modeling.research_program import PLAN
from local_self_modeling.validation import read_json, read_validation

ROOT = Path(__file__).resolve().parents[1]


def archive(name):
    return read_validation(ROOT / "results" / (name+".json.gz"))["result"]


class Irreversibility(TestCase):
    def test_exchangeable_worlds_and_multiple_error_budgets(self):
        laws = (((0, 0), (1, 0), 0), ((0, 0), (0, 1), 0))
        for f, reports, size in product(range(3), range(1, 4), range(1, 4)):
            menu = ((0,)*size, (1,)*size)
            cert = check(laws, menu, f, reports)
            self.assertEqual(cert["depth"], check(laws[::-1], menu, f, reports)["depth"])
            self.assertGreaterEqual(cert["depth"], size)
            self.assertGreater(len(cert["prefix"])*reports, 2*f)

    def test_joint_hit_does_not_require_identification(self):
        law = ((0, 0), (0, 1), 0)
        self.assertEqual(check([law, law], [[1]], 2)["depth"], 1)
        self.assertIsNone(check([law, law], [[0]], 0)["depth"])

    def test_contracts(self):
        for solver in (game, certificate):
            for menu in ([], [()], [(0,), (0, 1)]):
                with self.assertRaises(ValueError):
                    solver([], menu, 1)

    def test_failure_sets_are_incomparable(self):
        result = archive("irreversible-certification")
        self.assertEqual(sum(result["small_comparison"].values()), 98197)
        self.assertEqual(result["small_comparison"]["separate_win/online_loss"], 100)
        sample = result["small_first"]["separate_win/online_loss"]
        self.assertIsNone(check(sample["laws"], sample["menu"], 1)["depth"])
        other = deadline_example()
        self.assertIsNone(other["separate"])
        self.assertEqual(other["online"]["depth"], 4)

    def test_one_shot_boundary(self):
        row = archive("irreversible-certification")["examples"]["separate_loss/online_loss"]
        laws, menu = row["laws"], row["menu"]
        self.assertTrue(one_shot(laws, menu))
        self.assertEqual([check(laws, menu, 1, j)["depth"] for j in (1, 2, 3)], [None, None, 7])
        self.assertFalse(one_shot(laws, menu[::-1]))


class Memory(TestCase):
    def test_one_more_step_saves_a_state(self):
        rows = frontier.study(read_json(PLAN.read_bytes()))
        self.assertEqual(len(rows), 72)
        self.assertEqual(json.loads(json.dumps(rows)), archive("self-model-frontier"))
        self.assertEqual([len(frontier.minimum(2, 1, True, h))+2 for h in (4, 5)], [7, 6])
        self.assertIsNone(frontier.minimum(2, 1, False, 5))

    def test_independent_read_machine_lower_bound(self):
        # Three reads need four transient states. Four reads can reuse the
        # initial state after a mismatch, but still require a reset at capacity 2.
        for states, charge in ((3, 3), (2, 5)):
            for edges in product(range(-2, states), repeat=2*states):
                rows = [edges[i:i+2] for i in range(0, 2*states, 2)]
                try:
                    frontier.replay(rows, charge, 1, False, 5)
                except ValueError:
                    continue
                self.fail(rows)
        retry = [(1, 2), (-1, 0), (0, -2)]
        self.assertEqual(frontier.replay(retry, 4, 1, False, 5), 4)

    def test_inaccessible_charge_does_not_count_as_memory(self):
        table = frontier.minimum(1, 1, True, 5)
        self.assertEqual(len(table), 7)
        with self.assertRaises(ValueError):
            frontier.replay(table, 1, 1, False, 5)


class Formation(TestCase):
    def test_exact_transfer_and_reachability(self):
        rows = composition.study({})
        self.assertEqual(rows, archive("autonomous-composition"))
        for arm in ("C", "D"):
            full, ablated = rows["full"][arm], rows["ablation"][arm]
            self.assertEqual(full["transfer"], full["perfect"])
            self.assertEqual(ablated["transfer"]*2, ablated["perfect"])
            self.assertFalse(full["strict"]["some"]["blank"])
            self.assertTrue(full["neutral"]["probability_one"]["blank"])
            self.assertFalse(full["neutral"]["all"]["blank"])

    def test_internal_and_terminal_edits(self):
        data = archive("causal-self-model")
        for key, identity, repair in (("identity", True, None), ("blank", False, None),
                                      ("repeat", False, False), ("repair", False, True)):
            self.assertEqual(data[key], reference(identity, repair))
        for i in range(8):
            clean, live, shadow, spoof = data["repair"]["rows"][4*i:4*i+4]
            self.assertEqual(clean[-1], i % 2)
            self.assertEqual(live[-1], 1-i % 2)
            self.assertEqual(live[-2:], spoof[-2:])
            self.assertEqual(shadow[2:], clean[2:])
            self.assertNotEqual(live[2], spoof[2])

    def test_continuous_rejection_and_repair(self):
        word = (1, 1)
        self.assertFalse(holdout.compatible(word, Fraction(11, 36), 0))
        self.assertTrue(holdout.compatible(word, Fraction(9, 28), 0))
        self.assertEqual(holdout.path_edge(2), Fraction(9, 28))
        data = archive("cross-mechanism-holdout")
        self.assertEqual(sum(not r["agrees"] for r in data["continuous"]), 4)
        self.assertTrue(all(r["agrees"] for r in data["process_repair"]))
        self.assertEqual(holdout.structural()["disagreements"], 0)

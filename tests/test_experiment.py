from copy import deepcopy
import tempfile
from pathlib import Path
import unittest

from local_self_modeling.evidence import EvidenceError, encode_report, read_report, verify_report
from local_self_modeling.experiment import generate_report, run_case
from local_self_modeling.model import LAWS, Machine, Plant, Protocol, TOTAL_TICKS


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = generate_report()

    def test_all_cases_match_the_finite_acceptance_matrix(self):
        expected = {
            "full": (8, 16, 16, 0, 6, 4),
            "passive": (0, 20, 4, 16, 4, 2),
            "no_observation": (0, 32, 0, 32, 4, 2),
            "no_memory": (0, 16, 0, 16, 4, 2),
            "no_feedback": (8, 16, 16, 0, 4, 2),
            "swapped_model": (8, 16, 16, 0, 2, 0),
        }
        fields = (
            "exact_models", "held_out_queries", "held_out_correct", "held_out_ambiguous",
            "actual_flips", "single_action_flips",
        )
        cases = self.report["cases"]
        self.assertEqual(len(cases), 48)
        self.assertEqual(
            {(case["scenario"], tuple(case["law"]), case["initial_state"]) for case in cases},
            {(scenario, law, state) for scenario in expected for law in LAWS for state in (0, 1)},
        )
        for scenario, values in expected.items():
            with self.subTest(scenario=scenario):
                aggregate = self.report["summary"][scenario]
                self.assertEqual(aggregate["cases"], 8)
                self.assertEqual(aggregate["reachable_flips"], 6)
                self.assertEqual(tuple(aggregate[key] for key in fields), values)

    def test_probes_identify_the_law_and_predict_each_unseen_state(self):
        for law in LAWS:
            for initial_state in (0, 1):
                with self.subTest(law=law, initial_state=initial_state):
                    case = run_case("full", law, initial_state)
                    trace = case["trace"]
                    first_probe, second_probe = trace[2], trace[6]
                    self.assertEqual(
                        trace[3]["candidates"], [list(other) for other in LAWS if other[0] == law[0]]
                    )
                    self.assertEqual(trace[7]["candidates"], [list(law)])
                    held_out = [row for row in case["predictions"] if row["held_out"]]
                    self.assertEqual(
                        [(row["state"], row["action"]) for row in held_out],
                        sorted(((1 - first_probe["plant_observation_out"][0], 0),
                                (1 - second_probe["plant_observation_out"][0], 1))),
                    )
                    for row in held_out:
                        state, action = row["state"], row["action"]
                        expected = 1 - state if law[action] else state
                        self.assertEqual(row["predicted_state"], expected)
                    self.assertEqual(case["control"]["flipped"], 1 in law)

    def test_four_phases_use_local_message_ports(self):
        for case in self.report["cases"]:
            with self.subTest(scenario=case["scenario"], law=case["law"], state=case["initial_state"]):
                previous_state = case["initial_state"]
                trace = case["trace"]
                self.assertEqual([row["tick"] for row in trace], list(range(1, 13)))
                for index in range(0, len(trace), 4):
                    issue, relay, operate, settle = trace[index:index + 4]
                    self.assertEqual([r["phase"] for r in (issue, relay, operate, settle)],
                                     ["issue", "relay", "operate", "settle"])
                    action = issue["controller_action_out"]
                    self.assertIsNone(issue["memory_action_out"])
                    self.assertIsNone(issue["plant_observation_out"])
                    self.assertIsNone(relay["plant_observation_out"])
                    self.assertEqual(relay["memory_action_out"], action)
                    self.assertEqual(issue["plant_state"], previous_state)
                    self.assertEqual(relay["plant_state"], previous_state)
                    next_state = 1 - previous_state if case["law"][action] else previous_state
                    self.assertEqual(operate["plant_state"], next_state)
                    self.assertEqual(settle["plant_state"], next_state)
                    observation = [previous_state, action, next_state]
                    if case["scenario"] == "no_observation":
                        observation = None
                    self.assertEqual(operate["plant_observation_out"], observation)
                    for port in ("controller_action_out", "memory_action_out", "plant_observation_out"):
                        self.assertIsNone(settle[port])
                    if index == 8:
                        self.assertEqual(settle["candidates"], issue["candidates"])
                    previous_state = next_state

    def test_law_pairs_have_identical_passive_transcripts(self):
        for first in (0, 1):
            for initial in (0, 1):
                with self.subTest(first=first, initial=initial):
                    low = run_case("passive", (first, 0), initial)
                    high = run_case("passive", (first, 1), initial)
                    self.assertEqual(low["trace"][:8], high["trace"][:8])
                    self.assertEqual(low["learned_candidates"], [[first, 0], [first, 1]])
                    for prediction in low["predictions"]:
                        if prediction["action"] == 1:
                            self.assertIsNone(prediction["predicted_state"])

    def test_observation_and_memory_are_independently_needed(self):
        for law in LAWS:
            for initial in (0, 1):
                for scenario in ("no_observation", "no_memory"):
                    with self.subTest(law=law, initial=initial, scenario=scenario):
                        case = run_case(scenario, law, initial)
                        self.assertEqual(case["learned_candidates"], [list(item) for item in LAWS])
                        self.assertEqual(case["control"]["action"], 0)
                        for row in case["predictions"]:
                            self.assertIsNone(row["predicted_state"])

    def test_feedback_cut_and_model_swap_have_matched_training(self):
        for law in LAWS:
            for initial in (0, 1):
                with self.subTest(law=law, initial=initial):
                    full = run_case("full", law, initial)
                    cut = run_case("no_feedback", law, initial)
                    swap = run_case("swapped_model", law, initial)
                    for treatment in (cut, swap):
                        self.assertEqual(treatment["trace"][:8], full["trace"][:8])
                        self.assertEqual(treatment["predictions"], full["predictions"])
                        self.assertEqual(treatment["control"]["before"], full["control"]["before"])
                    self.assertEqual(cut["control_candidates"], [list(law)])
                    self.assertEqual(cut["control"]["action"], 0)
                    self.assertEqual(swap["control_candidates"], [list(reversed(law))])
                    if sum(law) == 1:
                        self.assertTrue(full["control"]["flipped"])
                        self.assertFalse(swap["control"]["flipped"])
                        self.assertNotEqual(full["control"]["action"], swap["control"]["action"])

    def test_machine_stops_after_control_round(self):
        machine = Machine(Plant((0, 0), 0))
        for _ in range(TOTAL_TICKS):
            machine = machine.step(Protocol())
        with self.assertRaisesRegex(ValueError, "completed"):
            machine.step(Protocol())


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.report = generate_report()

    def test_json_round_trip_and_reproducibility(self):
        text = encode_report(self.report)
        self.assertEqual(text, encode_report(generate_report()))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.json"
            path.write_text(text, encoding="utf-8")
            self.assertEqual(verify_report(read_report(path)), 48)

    def test_rejects_missing_and_duplicated_cases(self):
        missing = deepcopy(self.report)
        missing["cases"].pop()
        with self.assertRaisesRegex(EvidenceError, "48-case matrix"):
            verify_report(missing)
        duplicate = deepcopy(self.report)
        duplicate["cases"][1] = duplicate["cases"][0]
        with self.assertRaisesRegex(EvidenceError, r"cases\[1\]"):
            verify_report(duplicate)

    def test_rejects_truncated_and_tampered_traces(self):
        missing = deepcopy(self.report)
        missing["cases"][0]["trace"].pop()
        with self.assertRaisesRegex(EvidenceError, r"trace has 11 entries"):
            verify_report(missing)
        tampered = deepcopy(self.report)
        tampered["cases"][0]["trace"][2]["plant_observation_out"][2] = 1
        with self.assertRaisesRegex(EvidenceError, r"plant_observation_out\[2\] differs"):
            verify_report(tampered)

    def test_rejects_tampered_prediction_and_summary(self):
        tampered = deepcopy(self.report)
        tampered["cases"][0]["predictions"][0]["predicted_state"] = 1
        with self.assertRaisesRegex(EvidenceError, "predicted_state differs"):
            verify_report(tampered)
        self.report["summary"]["full"]["exact_models"] = 7
        with self.assertRaisesRegex(EvidenceError, "summary.full.exact_models differs"):
            verify_report(self.report)

    def test_rejects_boolean_and_float_aliases(self):
        for value in (False, 0.0):
            with self.subTest(value=value):
                self.report["cases"][0]["initial_state"] = value
                with self.assertRaisesRegex(EvidenceError, "initial_state has the wrong type"):
                    verify_report(self.report)

    def test_rejects_duplicate_json_keys_and_nonfinite_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.json"
            for text, message in (
                ('{"case": {"tick": 1, "tick": 2}}', "duplicate JSON key"),
                ('{"case": NaN}', "invalid JSON constant"),
            ):
                with self.subTest(text=text):
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaisesRegex(EvidenceError, message):
                        read_report(path)

from copy import deepcopy
import unittest

from local_self_modeling.evidence import EvidenceError
from local_self_modeling import framework_reference as reference
from local_self_modeling.framework import (
    BITS, CAPACITY, SLOTS, Assembly, BodyEpisode, CandidateRing, FrozenSignal, Memory,
    assemble, deploy, start_offset, try_candidate,
)
from local_self_modeling.framework_schedule import EpisodeGraph, explore
from local_self_modeling.framework_study import blocked_diagnosis, starts, trace_framework, verify_trace


class FrameworkTests(unittest.TestCase):
    def test_assembly_starts_disconnected_and_is_order_independent(self):
        blank = Assembly(1563)
        self.assertEqual(blank.ports, {})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            blank.close()
        self.assertEqual(assemble(1563, SLOTS), assemble(1563, SLOTS[::-1]))

    def test_commit_blocks_goal_and_waits_for_both_stores(self):
        body = BodyEpisode("standard", (0, 1, 1, 0))
        wiring = assemble(1563, SLOTS)
        memory = Memory(wiring)
        self.assertEqual(body.phase, 0)
        with self.assertRaisesRegex(ValueError, "only after model commit"):
            body.reveal(FrozenSignal(0))
        memory.receive(body.pulse(wiring.sensor))
        for latch in BITS:
            memory.write(latch)
        memory.receive(body.pulse(wiring.sensor))
        memory.write(1)
        with self.assertRaisesRegex(ValueError, "before both latch writes"):
            body.commit(wiring, memory)
        memory.write(0)
        model = body.commit(wiring, memory)
        with self.assertRaisesRegex(ValueError, "only after model commit"):
            body.reveal(FrozenSignal(model.bit))
        self.assertEqual(body.reveal(model), 0)

    def test_retained_wiring_is_causal_for_both_measurement_paths(self):
        for profile, candidate in (("standard", 1563), ("repaired", 13851)):
            row, trace = try_candidate(profile, candidate, detail=True)
            self.assertEqual((row, trace), reference.evaluate(profile, candidate, detail=True))
            self.assertEqual(try_candidate(profile, candidate, reverse=True, detail=True), (row, trace))
            hold = deploy(profile, candidate, row["router"])
            reference.check_deployment(profile, hold, row["router"])
            disconnected = row["router"][:2] * 2
            with self.assertRaisesRegex(EvidenceError, "matched intervention"):
                reference.check_deployment(profile, hold, disconnected)

    def test_blocked_sensing_and_unexpressive_memory_are_separate_failures(self):
        diagnosis = blocked_diagnosis()
        self.assertEqual(diagnosis["status"], "observational_alias")
        self.assertEqual(diagnosis["required_actions"], [0, 1])
        self.assertEqual(try_candidate("blocked", 1563)[0]["router"], None)
        # Signal is physically present, but both memory inputs are fixed at zero.
        for lut in range(256):
            self.assertIsNone(try_candidate("standard", lut)[0]["router"])
        context = (0, 0, 0, 0), (1, 0, 0, 0)
        left, right = (reference.course("standard", 0, item)[1] for item in context)
        self.assertNotEqual(left[0]["sample"], right[0]["sample"])
        self.assertEqual(left[0]["memory"], right[0]["memory"])

    def test_all_offsets_and_wrapped_seed_aliases(self):
        passing = {1: [0, 1, 1, 0], 4: [1, 0, 0, 1]}
        rows = [{"attempt": index, "router": passing.get(index)} for index in range(6)]
        self.assertEqual(starts(rows), reference.all_offsets(6, passing))
        self.assertEqual(start_offset(CAPACITY * 467 + 17), 17)
        ring = CandidateRing(CAPACITY * 12 + CAPACITY - 1)
        with self.assertRaisesRegex(ValueError, "does not match"):
            ring.advance({"attempt": 0, "router": None})
        ring.advance({"attempt": CAPACITY - 1, "router": None})
        self.assertEqual(ring.next, 0)

    def test_local_schedule_exhaustion_and_progress(self):
        graph = EpisodeGraph("standard", 1563, (0, 1, 1, 1))
        self.assertEqual(graph.rank(), 15)
        with self.assertRaisesRegex(ValueError, "inactive"):
            graph.step(("goal", None))
        row = explore("standard", 1563, (0, 1, 1, 1), {"max_states": 100, "max_transitions": 100})
        self.assertEqual(row["status"], "complete")
        self.assertGreater(row["transitions"], len(row["terminals"][0]["trace"]))
        bounds = explore("standard", 1563, (0, 1, 1, 1), {"max_states": 1, "max_transitions": 100})
        self.assertEqual(bounds["status"], "incomplete")

    def test_trace_verifier_rejects_omissions_and_changed_observations(self):
        trace = trace_framework("standard", 1560)
        self.assertEqual(verify_trace(trace), 4)
        missing = deepcopy(trace)
        missing["receipts"].pop(1)
        with self.assertRaisesRegex(EvidenceError, "receipts"):
            verify_trace(missing)
        forged = deepcopy(trace)
        forged["last_episode_trace"][0]["acquisition"][0]["sample"] ^= 1
        with self.assertRaisesRegex(EvidenceError, "sample"):
            verify_trace(forged)

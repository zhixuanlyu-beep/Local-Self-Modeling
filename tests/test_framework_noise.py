import unittest

from local_self_modeling.framework import CONTEXTS, BodyEpisode, try_candidate
from local_self_modeling.framework_noise import Faults, RedundantEpisode, RedundantFactory, SampleFrame
from local_self_modeling.framework_noise_study import frames, placements, sensor_matrix


class BoundedNoiseTests(unittest.TestCase):
    def test_sensor_and_delivery_matrices_match_independent_words(self):
        faults = placements(8)
        self.assertEqual(len(faults), 73)
        self.assertEqual(frames(execute=True), frames(execute=False))
        self.assertEqual(
            sensor_matrix(("standard", "repaired", "blocked"), faults, execute=True),
            sensor_matrix(("standard", "repaired", "blocked"), faults, execute=False),
        )

    def test_four_physical_samples_are_not_four_copies_of_one_measurement(self):
        class InstrumentedBody(RedundantEpisode):
            def __init__(self):
                super().__init__("repaired", CONTEXTS[0], Faults(1, 2))
                self.actuations = []

            def _apply(self, actuator, route):
                self.actuations.append((actuator, route))
                return super()._apply(actuator, route)

        physical = InstrumentedBody()
        ideal = BodyEpisode("repaired", CONTEXTS[0])
        self.assertEqual([physical.pulse(3) for _ in range(2)], [ideal.pulse(3) for _ in range(2)])
        self.assertEqual(physical.actuations, [(0, 1)] * 4 + [(1, 1)] * 4)
        self.assertEqual(physical.frames[0], (1, 0, None, 1))

    def test_ambiguous_unfinished_and_unlabeled_frames_fail_closed(self):
        frame = SampleFrame(size=3)
        frame.receive(0, 0)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            frame.close()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            frame.receive(0, 1)
        frame.receive(1, 1)
        frame.receive(2, None)
        with self.assertRaisesRegex(ValueError, "unique"):
            frame.close()
        with self.assertRaisesRegex(ValueError, "cannot be flipped and erased"):
            Faults(3, 3)

    def test_faults_preserve_causal_and_blocked_candidate_receipts(self):
        for profile, candidate in (("standard", 1563), ("repaired", 13851), ("blocked", 1563)):
            expected = try_candidate(profile, candidate, detail=True)
            for flip, erase in placements(8):
                factory = RedundantFactory(Faults(flip, erase))
                self.assertEqual(try_candidate(profile, candidate, detail=True, episode_factory=factory),
                                 expected)

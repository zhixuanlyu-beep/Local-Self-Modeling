import unittest

from local_self_modeling.framework import SLOTS, assemble
from local_self_modeling.framework_fair_admission import ActuatorQueue, Receipt
from local_self_modeling.framework_noise import Faults


class FairAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.wiring = assemble(1563, SLOTS)
        self.router = [1, 0, 0, 1]

    def lane(self, actuator, router=None):
        return ActuatorQueue("standard", actuator, 0, self.wiring, self.router if router is None else router)

    def test_writes_arrive_during_action_but_take_effect_in_fifo_order(self):
        lane = self.lane(0)
        other = self.lane(1)
        first = lane.enqueue_action(0, Faults(0, 1), Faults(2, 3))
        self.assertIsNone(lane.step())
        write = lane.enqueue_write(1)
        second = lane.enqueue_action(0)
        for tick in range(1, 12):
            other_write = other.enqueue_write(tick % 2)
            self.assertEqual(other.step(), Receipt(other_write, "write", tick % 2))
            completed = lane.step()
            if tick < 11:
                self.assertIsNone(completed)
        self.assertEqual((completed.ticket, completed.result["command"], completed.result["outcome"]), (first, 0, 0))
        self.assertEqual(lane.step(), Receipt(write, "write", 1))
        for _ in range(11):
            self.assertIsNone(lane.step())
        completed = lane.step()
        self.assertEqual((completed.ticket, completed.result["command"], completed.result["outcome"]), (second, 1, 0))
        self.assertFalse(lane.pending)

    def test_duplicate_absolute_writes_each_receive_an_ordered_receipt(self):
        lane = self.lane(0)
        tickets = [lane.enqueue_write(0) for _ in range(2)]
        self.assertEqual([lane.step(), lane.step()], [Receipt(ticket, "write", 0) for ticket in tickets])
        self.assertIsNone(lane.step())

    def test_rejected_model_releases_lane_for_the_next_write(self):
        lane = self.lane(0, [0, 1, 1, 0])
        action = lane.enqueue_action(0)
        write = lane.enqueue_write(1)
        for _ in range(10):
            self.assertIsNone(lane.step())
        rejected = lane.step()
        self.assertEqual((rejected.ticket, rejected.result["failure"], rejected.result["outcome"]),
                         (action, "effect_mismatch", None))
        self.assertEqual(lane.step(), Receipt(write, "write", 1))


if __name__ == "__main__":
    unittest.main()

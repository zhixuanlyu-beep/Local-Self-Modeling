from types import SimpleNamespace
import unittest

from local_self_modeling.framework_native_admission_study import read_payload
from local_self_modeling.native_admission_explore import clone, fingerprint


def graph(nodes, links, *, cycles=0):
    adjacent = {}
    for left, right in links:
        adjacent[left] = right
        adjacent[right] = left
    boundaries = {port for port in adjacent if port[0] == "F"}
    return SimpleNamespace(nodes=nodes, adj=adjacent, free=boundaries, cycles=cycles)


def exposed_packet(bit, root, selector, eraser):
    return graph({root: "g", selector: "g", eraser: "e"}, (
        (("F", "receipt"), (root, 0)), ((root, 1), (selector, 0)),
        ((root, 2), (selector, 2 - bit)), ((selector, 1 + bit), (eraser, 0)),
    ))


class NativeAdmissionTests(unittest.TestCase):
    def test_each_exploration_branch_owns_its_mutable_graph(self):
        original = exposed_packet(0, "root", "sel", "eraser")
        branch = clone(original)
        branch.nodes.pop("root")
        branch.adj.pop(("root", 0))
        branch.free.clear()
        self.assertIn("root", original.nodes)
        self.assertIn(("root", 0), original.adj)
        self.assertEqual(original.free, {("F", "receipt")})

    def test_port_key_ignores_cell_names_but_distinguishes_packet_bits(self):
        zero = exposed_packet(0, "root", "sel", "eraser")
        same = exposed_packet(0, "new-root", "new-sel", "new-eraser")
        one = exposed_packet(1, "root", "sel", "eraser")
        self.assertEqual(fingerprint(zero), fingerprint(same))
        self.assertNotEqual(fingerprint(zero), fingerprint(one))
        self.assertEqual(read_payload(zero, zero.adj["F", "receipt"], 1), (0,))
        self.assertEqual(read_payload(one, one.adj["F", "receipt"], 1), (1,))

    def test_closed_components_and_empty_wire_cycles_survive_the_key(self):
        wire = ((("F", "left"), ("F", "right")),)
        empty = graph({}, wire)
        detached = graph({"a": "e", "b": "e"}, (*wire, (("a", 0), ("b", 0))))
        renamed = graph({"x": "e", "y": "e"}, (*wire, (("y", 0), ("x", 0))))
        closed_wire = graph({}, wire, cycles=1)
        self.assertEqual(fingerprint(detached), fingerprint(renamed))
        self.assertNotEqual(fingerprint(empty), fingerprint(detached))
        self.assertNotEqual(fingerprint(empty), fingerprint(closed_wire))


if __name__ == "__main__":
    unittest.main()

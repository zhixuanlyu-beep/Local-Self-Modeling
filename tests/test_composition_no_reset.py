import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from local_self_modeling.composition_no_reset import solve, study
from local_self_modeling.native_composition_audit import audit, expected_changes


def replay(law, policy):
    transition, output, q = law
    while "probe" in policy:
        i = 2*q+policy["probe"]
        bit, q = output[i], transition[i]
        branch = policy["if_observed"]
        policy = branch["masked" if "masked" in branch else bit]
    if "identify_law" in policy:
        return policy["identify_law"]
    for cmd in policy["commit"]:
        i = 2*q+cmd
        bit, q = output[i], transition[i]
    return bit


class NoResetTest(unittest.TestCase):
    def test_diagnosis_succeeds_when_control_cannot(self):
        r = study()
        self.assertEqual(r["cases"], 3480)
        self.assertEqual(r["groups"]["impossible/impossible/possible"], 44)
        self.assertEqual(r["groups"]["possible/impossible/possible"], 340)
        self.assertEqual(r["histogram"]["diagnosis"], {"4": 3480})
        w = r["examples"]["impossible/impossible/possible"]
        for model, law in enumerate(w["laws"]):
            self.assertEqual(replay(law, w["strategies"][-1]), model)
        # The higher-capacity mechanism's first B enters a closed {1,2}
        # from which neither menu word succeeds. Initial A loops silently.
        low, high = w["laws"]
        self.assertEqual([row[2] for row in (low, high)], [1, 0])
        self.assertEqual((low[0][2],low[1][2]), (1,0))
        self.assertEqual((high[0][0],high[1][0]), (0,0))
        self.assertEqual(high[0][1], 1)
        self.assertEqual(set(high[0][2:]), {1,2})
        for q in (1,2):
            for word in w["menu"]:
                self.assertEqual(replay((*high[:2],q), {"commit": word}), 0)

    def test_common_control_without_diagnosis(self):
        w = study()["examples"]["possible/possible/possible"]
        self.assertEqual(w["costs"], [3,3,4])
        for law in w["laws"]:
            self.assertEqual(replay(law, w["strategies"][1]), 1)

    def test_native_audit_rejects_missing_and_wrong_rows(self):
        from hashlib import sha256
        from local_self_modeling import causal_composition, native_composition_bridge
        header = dict(schema="native-composition-campaign-v1",
                      upstream=native_composition_bridge.REV,
                      bridge=sha256(Path(native_composition_bridge.__file__).read_bytes()).hexdigest(),
                      oracle=sha256(Path(causal_composition.__file__).read_bytes()).hexdigest())
        row = dict(family="reversible", bias=[0,0], cases=64, sham_unchanged=16,
                   true_port_changes=expected_changes("reversible",0,0), late_output_spoofs=2)
        with TemporaryDirectory() as root:
            path = Path(root)/"test.jsonl"
            path.write_text(json.dumps(header)+"\n"+json.dumps(row)+"\n")
            self.assertEqual(audit(path, partial=True)["bodies_remaining"], 127)
            with self.assertRaisesRegex(ValueError,"incomplete"):
                audit(path)
            row["true_port_changes"] += 1
            path.write_text(json.dumps(header)+"\n"+json.dumps(row)+"\n")
            with self.assertRaisesRegex(ValueError,"independent oracle"):
                audit(path, partial=True)


if __name__ == "__main__":
    unittest.main()

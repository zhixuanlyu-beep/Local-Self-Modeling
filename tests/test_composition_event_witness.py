import json
from pathlib import Path
import unittest

from local_self_modeling.composition_event_witness import episode, study
from local_self_modeling.composition_online_delivery import online


class EventWitnessTest(unittest.TestCase):
    def test_persisted_witnesses_distinguish_freshness_and_common_mode(self):
        path = Path(__file__).resolve().parents[1]/"results/composition-event-witness.json"
        data = json.loads(path.read_text())
        for mode, record in data["false_examples"].items():
            laws,menu = record["laws"], tuple(map(tuple,record["menu"]))
            _, plan = online(laws,menu)
            law = laws[record["world"]]
            outcome,hit,trace = episode(law,menu,plan,mode,record["event"])
            self.assertEqual((outcome,hit),("false",True))
            self.assertEqual(trace[-1]["true"],0)
            self.assertEqual(len(set(b for _,b in trace[-1]["reports"])),1)
            self.assertEqual(all(i == trace[-1]["event"] for i,_ in trace[-1]["reports"]),
                             mode == "upstream")
            if mode == "stale_ignored":
                self.assertEqual(episode(law,menu,plan,"stale_checked",record["event"])[0],"abstain")
            for sensor in range(3):
                self.assertEqual(episode(law,menu,plan,"local",record["event"],sensor)[0],"confirmed")

    def test_exhaustive_changed_fault_positions(self):
        c = study()["scores"]
        self.assertEqual(c["local"]["injected"],106194)
        self.assertEqual(c["stale_ignored"]["false"],609)
        self.assertEqual(c["stale_checked"]["abstain"],28438)
        self.assertEqual(c["upstream"]["false"],1164)

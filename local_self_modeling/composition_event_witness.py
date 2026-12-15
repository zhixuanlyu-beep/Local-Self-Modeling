"""Replay same-event witnesses without exposing fixture state to the controller."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
import json
from pathlib import Path

from .composition_no_reset import cases
from .composition_online_delivery import online


class Fixture:
    def __init__(self, law):
        t,e,self.state = law
        self.table = tuple(zip(e,t))
        self.truth = []

    def apply(self, cmd, mode, slot, sensor):
        bit,self.state = self.table[2*self.state+cmd]
        event = len(self.truth)
        payload = [(event, bit)]*3
        triggered = event == slot
        if triggered and mode == "local":
            payload[sensor] = (event, 1-bit)
        if triggered and mode == "upstream":
            payload = [(event, 1-bit)]*3
        if triggered and mode.startswith("stale"):
            if not self.truth:
                raise AssertionError("a stale report needs a previous event")
            payload = [(event-1, self.truth[-1]["true"])]*3
        self.truth.append(dict(event=event, command=cmd, true=bit, reports=payload, injected=triggered))
        return payload


def decision(node, event, payload, require_event):
    if len(payload) != 3 or any(b not in (0,1) for _,b in payload):
        return None
    if require_event and any(j != event for j,_ in payload):
        return None
    bit = int(sum(b for _,b in payload) >= 2)
    return node["output"].get(bit)


def verify_delivery(law, menu, truth):
    """Reconstruct score without trusting the fixture's labeled outcome."""
    t,e,state = law
    suffix = []
    for i,record in enumerate(truth):
        a = record["command"]
        true, state = e[2*state+a], t[2*state+a]
        if record["event"] != i or record["true"] != true:
            raise AssertionError("fixture truth log disagrees with replay")
        suffix.append(a)
    return bool(truth) and tuple(suffix[-4:]) in menu and true == 1


def episode(law, menu, plan, mode, slot=-1, sensor=0):
    f = Fixture(law)
    tick = 0
    node = plan
    while node not in (None, "success"):
        packet = f.apply(node["action"], mode, slot, sensor)
        node = decision(node, tick, packet, mode != "stale_ignored")
        tick += 1
    verified = verify_delivery(law, menu, f.truth)
    outcome = "abstain" if node is None else "confirmed" if verified else "false"
    return outcome, any(row["injected"] for row in f.truth), f.truth


def study():
    scores = {name:Counter() for name in ("clean","local","upstream","stale_checked","stale_ignored")}
    examples = {}
    pairs = 0
    for laws,menu in cases():
        depth, plan = online(laws,menu)
        if plan is None:
            raise AssertionError("base policy missing")
        pairs += 1
        faults = [("clean",-1,0)]
        faults += [("local",i,s) for i,s in product(range(depth),range(3))]
        faults += [("upstream",i,0) for i in range(depth)]
        faults += [(name,i,0) for name,i in product(("stale_checked","stale_ignored"),range(1,depth))]
        for world,(mode,step,sensor) in product(range(2),faults):
            result, hit, trace = episode(laws[world],menu,plan,mode,step,sensor)
            scores[mode][result] += 1
            if hit:
                scores[mode]["injected"] += 1
            elif mode != "clean":
                scores[mode]["unreached"] += 1
            if result == "false":
                examples.setdefault(mode, dict(laws=laws,world=world,menu=menu,
                                               event=step,trace=trace))
    if any(scores[name]["false"] for name in ("clean","local","stale_checked")):
        raise AssertionError("negative controls did not protect the score")
    return dict(pairs=pairs, scores=scores, false_examples=examples)


def render():
    return json.dumps(study(), indent=2, sort_keys=True)+"\n"


if __name__ == "__main__":
    p = ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--verify", action="store_true")
    a = p.parse_args()
    out = Path(__file__).resolve().parents[1]/"results/composition-event-witness.json"
    data = render()
    if a.verify:
        if out.read_text() != data:
            raise SystemExit("event witness replay mismatch")
        print("Verified event witness replay")
    else:
        out.write_text(data)

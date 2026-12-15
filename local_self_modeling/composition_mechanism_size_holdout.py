"""Frozen two-state learner vs withheld three-state mechanisms."""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
from .composition_mechanism_capacity import AB, WORLDS, trace

CAL_N = 14  # All nonempty binary words of length <= 3.
MENU_N = 16
WORDS = tuple(w for d in range(1, 6) for w in product(AB, repeat=d))


def signature(t, e, start):
    states = [start]
    bits = bytearray()
    for q in states:
        i = 2*q
        bits.extend(e[i:i+2])
        if len(states) < 31:
            states.extend(t[i:i+2])
    return bytes(bits)


def shortest_separator(a, b):
    ta, ea, qa = a
    tb, eb, qb = b
    queue = [(qa, qb, ())]
    seen = set()
    for p, q, word in queue:
        if (p, q) in seen:
            continue
        seen.add((p, q))
        for u in AB:
            i, j = 2*p+u, 2*q+u
            if ea[i] != eb[j]:
                return word+(u,)
            queue.append((ta[i], tb[j], word+(u,)))
    return None


def predict(trained_catalog, calibration):
    """Only the calibration vector is available to the two-state learner."""
    return trained_catalog.get(calibration)


def study():
    catalog = {}
    for w in WORLDS:
        law = w[:4], w[4:8], w[8]
        sig = signature(*law)
        if sig != bytes(trace(w, p)[-1] for p in WORDS):
            raise AssertionError("independent trace simulation disagrees")
        key = sig[:CAL_N]
        if key in catalog and catalog[key][0] != sig:
            raise AssertionError("calibration does not identify two-state behavior")
        catalog[key] = sig, law

    three = {}
    for t in product(range(3), repeat=6):
        for e in product(AB, repeat=6):
            law = (t, e, 0)
            three.setdefault(signature(*law), law)
    counts = dict(two_state_equivalent=0, rejected_at_calibration=0,
                  compatible_out_of_class=0, uniquely_wrong_choice=0,
                  wrong_terminal_prediction_at_depth_four=0,
                  wrong_unique_menu_pairs=0, unreachable_when_predicted_reachable=0)
    witness = None
    for sig, law in sorted(three.items()):
        chosen = predict(catalog, sig[:CAL_N])
        if chosen is None:
            counts["rejected_at_calibration"] += 1
            continue
        pred, model = chosen
        if pred == sig:
            counts["two_state_equivalent"] += 1
            continue
        counts["compatible_out_of_class"] += 1
        expected = pred[CAL_N:CAL_N+MENU_N]
        actual = sig[CAL_N:CAL_N+MENU_N]
        misses = [i for i, (p, q) in enumerate(zip(expected, actual)) if (p, q) == (1, 0)]
        extras = [i for i, (p, q) in enumerate(zip(expected, actual)) if (p, q) == (0, 1)]
        counts["wrong_terminal_prediction_at_depth_four"] += bool(misses or extras)
        counts["wrong_unique_menu_pairs"] += len(misses)*len(extras)
        counts["unreachable_when_predicted_reachable"] += len(misses)*actual.count(0)-len(misses)**2
        if not misses or not extras:
            continue
        counts["uniquely_wrong_choice"] += 1
        if witness is None:
            a, b = misses[0], extras[0]
            sep = shortest_separator(model, law)
            if sep is None or len(sep) != 4:
                raise AssertionError("independent search did not verify witness")
            witness = dict(two_state_law=model, withheld_law=law, calibration=list(sig[:CAL_N]),
                           menu=[WORDS[CAL_N+a], WORDS[CAL_N+b]], model_terminal=[1,0],
                           withheld_terminal=[0,1], shortest_separator=sep)
    if sum(counts[k] for k in ("two_state_equivalent", "rejected_at_calibration",
                              "compatible_out_of_class")) != len(three):
        raise AssertionError("incomplete partition")
    return dict(two_state_behaviors=len(catalog), enumeration=3**6*2**6,
                distinct_behaviors=len(three), counts=counts, witness=witness)


def render():
    return json.dumps(study(), indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    p = ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = p.parse_args()
    path = Path(__file__).resolve().parents[1] / "results/composition-mechanism-size-holdout.json"
    data = render()
    if args.verify:
        if path.read_text() != data:
            raise SystemExit("replay mismatch")
        print("Verified hidden-state size holdout results")
    else:
        path.write_text(data)

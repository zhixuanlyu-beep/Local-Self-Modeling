"""Development controls for composite prediction; finite, synthetic, not blind."""
from collections import Counter
from itertools import product
import argparse
import json
from pathlib import Path

S = range(8)
BITS = (1, 2, 4)
FAMILIES = ("reversible", "lossy")


def gate(family, action, x):
    low, mid, high = (x >> i & 1 for i in range(3))
    if family == "reversible":
        return x ^ (mid & high) if action == 0 else (x << 1 & 7) | high
    return (x & 6) | (mid & high) if action == 0 else (x & 3) | ((low | mid) << 2)


def environment(family, bias, x, commands, coupled=False):
    for act in reversed(commands) if coupled and len(commands) == 2 else commands:
        x = gate(family, act, x ^ bias[act]) ^ bias[act]
    return x


def learn(probes):
    a, b = ([None] * len(S), [None] * len(S))
    for act, x, y in probes:
        table = (a, b)[act]
        if table[x] is not None:
            raise ValueError("duplicate probe")
        table[x] = y
    if any(y is None for y in a + b):
        raise ValueError("incomplete probe log")
    return tuple(a), tuple(b)


def predict(tables, x):
    a, b = tables
    return b[a[x]], a[b[x]]


def mask(endpoints, goal):
    return sum((x == goal) << i for i, x in enumerate(endpoints))


def run(family):
    s = Counter()
    witness = None
    for bias in product(S, repeat=2):
        probes = tuple((a, x, environment(family, bias, x, (a,))) for a, x in product(range(2), S))
        assert probes == tuple((a, x, environment(family, bias, x, (a,), True))
                               for a, x in product(range(2), S))
        tables = learn(probes)
        a, b = tables
        compiled = {(x, g): mask(predict(tables, x), g) for x, g in product(S, repeat=2)}
        for x in S:
            physical = tuple(environment(family, bias, x, commands) for commands in ((0, 1), (1, 0)))
            coupled = tuple(environment(family, bias, x, commands, True) for commands in ((0, 1), (1, 0)))
            guess = predict(tables, x)
            if physical != coupled:
                s["conflict_initial_states"] += 1
                if witness is None:
                    goal = physical[0]
                    witness = dict(bias=list(bias), initial=x, goal=goal, world_masks=[mask(y, goal) for y in (physical, coupled)])
            for g in S:
                truth = mask(physical, g)
                s["queries"] += 1
                s["planned_mask_correct"] += mask(guess, g) == truth
                s["compiled_mask_correct"] += compiled[x, g] == truth
                s["order_blind_mask_correct"] += mask((guess[0], guess[0]), g) == truth
                s["conflict_goals"] += truth != mask(coupled, g)
            for row, bit in product(S, BITS):
                ta = tuple(y ^ bit if i == row else y for i, y in enumerate(a))
                changed = predict((ta, b), x)
                expected = (b[a[x] ^ bit] if x == row else physical[0],
                            physical[1] ^ bit if b[x] == row else physical[1])
                # Replacing just the shadow copy may not affect the frozen planner input.
                shadow = ta
                sham = predict(tables, x)
                # Same reported endpoints can be hard-wired after the planner, but
                # the planner trace remains unmodified in that negative control.
                reported, trace = changed, guess
                s["interventions"] += 1
                s["exact_intervention_vectors"] += changed == expected
                s["sham_unchanged"] += shadow != a and sham == physical
                s["active_changes"] += changed != physical
                s["output_spoof_matches_active"] += reported == expected and reported != physical
                s["output_spoof_path_rejected"] += trace != expected and reported != physical
                s["transit_effect_erased"] += x == row and changed[0] == physical[0]
    return dict(sorted(s.items()), smallest_in_loop_counterexample=witness)


def study():
    return {f: run(f) for f in FAMILIES}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    opts = parser.parse_args()
    data = study()
    if opts.verify:
        frozen = Path(__file__).parents[1] / "results" / "causal-composition.json"
        if data != json.loads(frozen.read_text()):
            raise SystemExit("causal-composition replay differs")
        print("Verified both mechanism families and the adverse worlds.")
    else:
        print(json.dumps(data, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

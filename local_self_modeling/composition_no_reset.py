"""Control and diagnosis in the ongoing run, with no free return to reset."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import cache
from itertools import product
import json
from pathlib import Path

from .composition_mechanism_capacity import AB, WORLDS
from .composition_mechanism_size_holdout import CAL_N, MENU_N, WORDS, signature


def solve(laws, menu, objective, visible=True):
    initial = tuple((i, law[2]) for i, law in enumerate(laws))

    @cache
    def good(model, state, word):
        transitions, outputs, _ = laws[model]
        for command in word:
            k = 2 * state + command
            outcome, state = outputs[k], transitions[k]
        return outcome == 1

    def terminal(belief):
        if objective == "diagnose":
            return len(belief) == 1
        return any(all(good(i, q, w) for i, q in belief) for w in menu)

    def branch(belief, command):
        outcomes = defaultdict(list)
        for i, q in belief:
            t, e, _ = laws[i]
            k = 2 * q + command
            outcomes[e[k] if visible else None].append((i, t[k]))
        return tuple(tuple(b) for b in outcomes.values())

    graph = {}
    pending = [initial]
    for belief in pending:
        if belief in graph:
            continue
        graph[belief] = tuple(branch(belief, a) for a in AB)
        pending.extend(s for children in graph[belief] for s in children if s not in graph)
    if len(graph) > 11:
        raise AssertionError("belief universe exceeds two-state/three-state model")
    rank = {s: 0 for s in graph if terminal(s)}
    for depth in range(1, len(graph)+1):
        layer = {s: depth for s, edges in graph.items()
                 if s not in rank and any(all(t in rank for t in children) for children in edges)}
        if not layer:
            break
        rank.update(layer)

    # Independent bounded policy-tree check: represent the two laws by index
    # in a state tuple, using -1 for an impossible law; evaluate each bit branch.
    @cache
    def feasible(st, remaining):
        active = [i for i, s in enumerate(st) if s >= 0]
        if objective == "diagnose":
            won = len(active) == 1
        else:
            won = False
            for word in menu:
                last = []
                for i in active:
                    t, e, _ = laws[i]
                    x = st[i]
                    for a in word:
                        last_bit = e[2*x+a]
                        x = t[2*x+a]
                    last.append(last_bit)
                won |= all(last)
        if won or remaining == 0:
            return won
        for a in AB:
            ts = []
            for bit in (AB if visible else (None,)):
                child = tuple(
                    laws[i][0][2*s+a]
                    if s >= 0 and (bit is None or laws[i][1][2*s+a] == bit)
                    else -1 for i, s in enumerate(st)
                )
                if child != (-1, -1):
                    ts.append(child)
            if all(feasible(t, remaining-1) for t in ts):
                return True
        return False

    depth = rank.get(initial)
    every = tuple(law[2] for law in laws)
    if depth is None:
        if feasible(every, len(graph)):
            raise AssertionError("fixed-point loss disagrees with direct policy trees")
    elif not feasible(every, depth) or (depth > 0 and feasible(every, depth-1)):
        raise AssertionError("fixed-point depth disagrees with direct policy trees")

    def strategy(belief):
        d = rank[belief]
        if d == 0:
            if objective == "diagnose":
                return {"identify_law": belief[0][0]}
            return {"commit": next(w for w in menu if all(good(i, q, w) for i, q in belief))}
        for a, children in enumerate(graph[belief]):
            if all(rank.get(child, d) < d for child in children):
                observations = sorted({laws[i][1][2*q+a] for i, q in belief}) if visible else ["masked"]
                # branch() preserves insertion order, which need not be bit order.
                branch_ids = list(dict.fromkeys(laws[i][1][2*q+a] for i, q in belief)) if visible else observations
                return {"probe": a, "if_observed": {b: strategy(child)
                         for b, child in zip(branch_ids, children)}}
        raise AssertionError("winning rank lacks a witness")

    return depth, None if depth is None else strategy(initial)


def cases():
    low = {}
    for w in WORLDS:
        law = w[:4], w[4:8], w[8]
        s = signature(*law)
        low[s[:CAL_N]] = (s, law)
    high = {}
    for t in product(range(3), repeat=6):
        for e in product(AB, repeat=6):
            law = (t, e, 0)
            high.setdefault(signature(*law), law)
    for sig, heldout in sorted(high.items()):
        if (pair := low.get(sig[:CAL_N])) is None:
            continue
        pred, law = pair
        low_only = []
        high_only = []
        for j in range(CAL_N, CAL_N+MENU_N):
            if (pred[j], sig[j]) == (1, 0):
                low_only.append(WORDS[j])
            elif (pred[j], sig[j]) == (0, 1):
                high_only.append(WORDS[j])
        for left, right in product(low_only, high_only):
            yield (law, heldout), (left, right)


def study():
    hist = {key: Counter() for key in ("observed_control", "masked_control", "diagnosis")}
    joint = Counter()
    examples = {}
    total = 0
    for laws, menu in cases():
        total += 1
        seen, p = solve(laws, menu, "control")
        masked, q = solve(laws, menu, "control", visible=False)
        diag, r = solve(laws, menu, "diagnose")
        if masked is not None and (seen is None or seen > masked):
            raise AssertionError("discarding observations should not beat full access")
        for key, d in zip(hist, (seen, masked, diag)):
            hist[key]["impossible" if d is None else str(d)] += 1
        label = "/".join("possible" if d is not None else "impossible" for d in (seen, masked, diag))
        joint[label] += 1
        examples.setdefault(label, dict(laws=laws, menu=menu, costs=[seen,masked,diag],
                                        strategies=[p,q,r]))
    return dict(cases=total, histogram=hist, groups=joint,
                group_order=("observed_control", "masked_control", "diagnosis"), examples=examples)


def render():
    return json.dumps(study(), sort_keys=True, indent=2) + "\n"


if __name__ == "__main__":
    p = ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = p.parse_args()
    path = Path(__file__).resolve().parents[1] / "results/composition-no-reset.json"
    data = render()
    if args.verify:
        if data != path.read_text():
            raise SystemExit("replay mismatch")
        print("Verified paired no-reset results and bounded policies")
    else:
        path.write_text(data)

"""Online delivery when at most one report can invert the true output."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path

from .composition_no_reset import cases, solve
from .composition_online_delivery import online

DONE = ((), ())


def game(laws, menu, errors, reports=1):
    menu = frozenset(map(tuple, menu))
    lengths = {len(word) for word in menu}
    if len(lengths) != 1 or 0 in lengths or errors < 0:
        raise ValueError('need equal nonempty words and nonnegative errors')
    width = lengths.pop()
    if reports < 1:
        raise ValueError('need at least one report')
    full_mask = (1 << reports) - 1
    start = tuple((i, law[2], errors) for i, law in enumerate(laws)), ()
    graph = {}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node in graph:
            continue
        belief, tail = node
        graph[node] = []
        for a in (0, 1):
            word = tail+(a,)
            moves = tuple((i, laws[i][0][2*q+a], k, laws[i][1][2*q+a])
                          for i,q,k in belief)
            successors = {}
            for reported in range(full_mask+1):
                distance = (reported.bit_count(), (reported ^ full_mask).bit_count())
                eligible = [(i,q,k-distance[b],b) for i,q,k,b in moves if k >= distance[b]]
                if eligible:
                    successors[reported] = (
                        DONE if word in menu and all(m[3] == 1 for m in eligible)
                        else (tuple(m[:3] for m in eligible), word[1:] if len(word) == width else word))
            graph[node].append(successors)
            queue.extend(v for v in successors.values() if v != DONE)
    ranks = {DONE: 0}
    for depth in range(1,len(graph)+1):
        new = {n: depth for n, options in graph.items() if n not in ranks and any(
            all(v in ranks for v in successors.values()) for successors in options
        )}
        if not new:
            break
        ranks.update(new)

    def plan(node):
        if node == DONE:
            return "delivered"
        for a, choices in enumerate(graph[node]):
            if all(ranks.get(v, ranks[node]) < ranks[node] for v in choices.values()):
                return {"action":a, "reported":{b:plan(v) for b,v in choices.items()}}
        raise AssertionError("winning rank has no strategy")

    return ranks.get(start), plan(start) if start in ranks else None


def study():
    matrix = {}
    examples = {}
    ref_stats = Counter()
    regained_losses = Counter()
    for laws, menu in cases():
        base, _ = game(laws, menu, 0)
        ref, _ = online(laws, menu)
        if base != ref:
            raise AssertionError("zero-error ablation does not preserve prior result")
        perturbed, plan = game(laws, menu, 1)
        if base is None or (perturbed is not None and perturbed < base):
            raise AssertionError("unexpected robustness envelope")
        def tag(value):
            return "impossible" if value is None else str(value)
        ref_stats[tag(perturbed)] += 1
        separate, _ = solve(laws, menu, 'control')
        regroup = ('separate_loses' if separate is None else 'separate_wins',
                   'noisy_online_loses' if perturbed is None else 'noisy_online_wins')
        regained_losses['/'.join(regroup)] += 1
        matrix.setdefault(tag(base), Counter())[tag(perturbed)] += 1
        label = "impossible" if perturbed is None else "worst_finite"
        if label not in examples or (label == "worst_finite" and perturbed > examples[label]["commands"]):
            examples[label] = dict(laws=laws,menu=menu,commands=perturbed,zero_error=base,policy=plan)
    return dict(total=sum(ref_stats.values()), one_error=ref_stats, matrix=matrix, boundary_comparison=regained_losses, examples=examples)


def render():
    return json.dumps(study(), indent=2, sort_keys=True)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--verify", action="store_true")
    args=p.parse_args()
    path=Path(__file__).resolve().parents[1]/"results/composition-delivery-feedback.json"
    data=render()
    if args.verify:
        if data != path.read_text():
            raise SystemExit("feedback ablation replay mismatch")
        print("Verified one-error delivery ablation")
    else:
        path.write_text(data)

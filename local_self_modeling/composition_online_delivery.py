"""No-reset objective with probe suffixes eligible for delivery."""
import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path

from .composition_no_reset import cases, solve

DELIVERED = ((), ())


def online(laws, menu):
    menu = frozenset(map(tuple, menu))
    start = tuple((i, w[2]) for i, w in enumerate(laws)), ()
    graph = {}
    pending = deque([start])
    while pending:
        node = pending.popleft()
        if node in graph:
            continue
        belief, old = node
        choices = []
        for a in (0,1):
            word = old+(a,)
            groups = defaultdict(list)
            for i, q in belief:
                t, e, _ = laws[i]
                j = 2*q+a
                groups[e[j]].append((i,t[j]))
            branches = {b: DELIVERED if b == 1 and word in menu
                        else (tuple(next_states), word[-3:])
                        for b,next_states in sorted(groups.items())}
            choices.append(branches)
            pending.extend(x for x in branches.values() if x != DELIVERED)
        graph[node] = choices
    ranks = {DELIVERED: 0}
    for depth in range(1,len(graph)+1):
        layer = {s:depth for s, choices in graph.items() if s not in ranks
                 and any(all(x in ranks for x in branches.values()) for branches in choices)}
        if not layer:
            break
        ranks.update(layer)

    def plan(node):
        if node == DELIVERED:
            return "success"
        for a, branches in enumerate(graph[node]):
            if all(ranks.get(x, ranks[node]) < ranks[node] for x in branches.values()):
                return {"action": a, "output": {b: plan(x) for b,x in branches.items()}}
        raise AssertionError("winning state without strategy")

    return ranks.get(start), plan(start) if start in ranks else None


def study():
    hist = Counter()
    formerly_impossible = Counter()
    witness = None
    for laws, menu in cases():
        cost, policy = online(laws, menu)
        key = "impossible" if cost is None else str(cost)
        hist[key] += 1
        old, plan = solve(laws,menu,"control")
        if old is None:
            formerly_impossible[key] += 1
            if witness is None:
                witness = dict(laws=laws, menu=menu, commands=cost, strategy=policy)
        elif cost is None or cost > old+4:
            raise AssertionError("old admissible policy must still work")
    return dict(total=sum(hist.values()), commands_histogram=hist,
                formerly_impossible_histogram=formerly_impossible, example=witness)


def render():
    return json.dumps(study(), sort_keys=True, indent=2)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = p.parse_args()
    out = Path(__file__).resolve().parents[1]/"results/composition-online-delivery.json"
    data = render()
    if args.verify:
        if out.read_text() != data:
            raise SystemExit("online delivery replay mismatch")
        print("Verified finite-state online delivery results")
    else:
        out.write_text(data)

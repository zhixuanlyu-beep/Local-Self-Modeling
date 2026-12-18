"""Finite minimax delivery with either raw feedback or an exact survivor-set oracle.

The oracle has already performed all filtering on the unobserved tape. Its own
memory is not charged to the controller. Both interfaces observe their history.
"""
from collections import defaultdict, deque
from itertools import product


def validate(laws, menu, errors):
    if not laws or type(errors) is not int or errors < 0:
        raise ValueError("need candidates and a nonnegative integer error budget")
    if (not menu or not menu[0] or len(set(map(len, menu))) != 1
            or any(a not in (0, 1) for word in menu for a in word)):
        raise ValueError("need nonempty binary menu words of the same length")
    for transitions, outputs, start in laws:
        size = len(transitions) // 2
        if (not 0 <= start < size or len(outputs) != 2*size or len(transitions) != 2*size
                or any(v not in (0, 1) for v in outputs)
                or any(not 0 <= q < size for q in transitions)):
            raise ValueError("malformed binary machine")


def rank_graph(graph):
    """0 is a successful stop. Other IDs index action -> observable label -> ID."""
    ranks = {0: 0}
    agenda = deque([0])
    missing, parents = {}, defaultdict(list)
    decision = {}
    for node, actions in graph.items():
        for a, branches in enumerate(actions):
            children = set(branches.values())
            missing[node, a] = len(children)
            for child in children:
                parents[child].append((node, a))
    while agenda:
        done = agenda.popleft()
        for node, a in parents[done]:
            missing[node, a] -= 1
            if missing[node, a] == 0 and node not in ranks:
                ranks[node] = ranks[done]+1
                decision[node] = a
                agenda.append(node)
    return ranks, decision


def solve(laws, menu, errors, *, reduced):
    """Return the exact game and strategy or a closed obstruction, without a horizon."""
    menu = tuple(map(tuple, menu))
    validate(laws, menu, errors)
    words = set(menu)
    prefixes = {w[:i] for w in menu for i in range(1, len(w))}
    # Each alternative is a complete vector of residual budgets, in live ID order.
    start = tuple((i, law[2]) for i, law in enumerate(laws)), ((errors,)*len(laws),), ()
    states = {start: 1}
    pending = [start]
    graph = {}
    for state in pending:
        live, possible, tail = state
        actions = []
        for a in (0, 1):
            word = tail+(a,)
            suffix = max((p for p in prefixes if word[-len(p):] == p), key=len, default=())
            advance = []
            for i, q in live:
                k = 2*q+a
                advance.append((i, laws[i][0][k], laws[i][1][k]))
            observations = defaultdict(set)
            for profile, report in product(possible, (0, 1)):
                updated = tuple((i, s, bit, k-(report != bit))
                                for (i, s, bit), k in zip(advance, profile) if k >= (report != bit))
                if updated:
                    mask = tuple(i for i, _, _, _ in updated)
                    label = mask if reduced else report
                    observations[label].add(updated)
            edges = {}
            for label, explanations in observations.items():
                one = next(iter(explanations))
                remaining = tuple((i, s) for i, s, _, _ in one)
                if word in words and all(bit for _, _, bit, _ in one):
                    edges[label] = 0
                    continue
                budgets = tuple(sorted(tuple(k for _, _, _, k in row) for row in explanations))
                child = remaining, budgets, suffix
                if child not in states:
                    states[child] = len(states)+1
                    pending.append(child)
                edges[label] = states[child]
            actions.append(edges)
        graph[states[state]] = actions
    ranks, policy = rank_graph(graph)
    # Every action at a losing node has a branch in the losing region.
    losses = {node: [next(label for label, child in edges.items() if child not in ranks)
                     for edges in actions] for node, actions in graph.items() if node not in ranks}
    return dict(depth=ranks.get(1), states=pending, graph=graph, ranks=ranks,
                actions=policy, traps=losses)


def replay_policy(laws, menu, errors, result, *, reduced):
    """Simulate the chosen strategy using raw traces, without graph state internals."""
    if result["depth"] is None:
        raise ValueError("cannot replay a losing strategy")
    menu = set(map(tuple, menu))
    width = len(next(iter(menu)))
    paths = worst = 0
    # Each surviving law generates one true tape for this action history.
    pending = [(1, (), tuple((i, q, 0) for i, (_, _, q) in enumerate(laws)))]
    while pending:
        node, actions, possible = pending.pop()
        if len(actions) >= result["depth"]:
            raise ValueError("did not stop by the claimed depth")
        a = result["actions"][node]
        for report in (0, 1):
            after, outcomes = [], []
            for i, q, spent in possible:
                nxt, out, _ = laws[i]
                cost = spent + (out[2*q+a] != report)
                if cost <= errors:
                    after.append((i, nxt[2*q+a], cost))
                    outcomes.append(out[2*q+a])
            if not after:
                continue
            key = tuple(i for i, _, _ in after) if reduced else report
            child = result["graph"][node][a][key]
            word = actions + (a,)
            if not child:
                if word[-width:] not in menu or not all(outcomes):
                    raise ValueError("uncertified stop")
                paths += 1
                worst = max(worst, len(word))
            else:
                pending.append((child, word, after))
    if worst != result["depth"]:
        raise ValueError("worst case not attained")
    return paths


def dominates(hard, easy):
    """All pair sums weakly larger, for profiles on identical nonempty supports."""
    if not hard or len(hard) != len(easy) or min(*hard, *easy) < 0:
        raise ValueError("expected two nonnegative profiles on the same nonempty support")
    return all(hard[i]+hard[j] >= easy[i]+easy[j]
               for i in range(len(hard)) for j in range(i))


def projection(budgets, truths):
    """Choose a dominating virtual update, reading only the next survivor set.

    Return None if two or more on both sides prevent a universal choice.
    The caller aligns both inputs to the *new* observed support.
    """
    if len(budgets) != len(truths) or not budgets:
        raise ValueError("need aligned nonempty vectors")
    possible = []
    for r in (0, 1):
        remaining = tuple(k-(b != r) for k, b in zip(budgets, truths))
        if min(remaining) >= 0:
            possible.append(remaining)
    return next((v for v in possible if all(dominates(v, u) for u in possible)), None)

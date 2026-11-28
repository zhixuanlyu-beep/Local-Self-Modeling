"""Exact adaptive and fixed-probe diagnosis for finite deterministic worlds."""

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, TypeAlias


Belief: TypeAlias = frozenset[str]
Transition: TypeAlias = tuple[int, str]
BeliefGraph: TypeAlias = dict[Belief, tuple[dict[int, Belief], ...]]


@dataclass(frozen=True)
class Experiment:
    """Each hidden state carries the immutable target label of its world."""

    actions: tuple[str, ...]
    initial: Belief
    labels: dict[str, str]
    transitions: dict[str, tuple[Transition, ...]]

    def labels_at(self, belief: Belief) -> set[str]:
        return {self.labels[state] for state in belief}

    def observe(self, belief: Belief, action: int) -> dict[int, Belief]:
        branches: dict[int, set[str]] = {}
        for state in belief:
            observation, successor = self.transitions[state][action]
            branches.setdefault(observation, set()).add(successor)
        return {observation: frozenset(branches[observation]) for observation in sorted(branches)}


def reachable_beliefs(experiment: Experiment, *, roots: Iterable[Belief] | None = None) -> BeliefGraph:
    graph = {}
    pending = [experiment.initial] if roots is None else list(roots)
    while pending:
        belief = pending.pop()
        if belief in graph:
            continue
        actions = tuple(experiment.observe(belief, index) for index in range(len(experiment.actions)))
        graph[belief] = actions
        pending.extend(successor for branches in actions for successor in branches.values())
    return graph


def adaptive_policy(experiment: Experiment, *, terminal: Callable[[Belief], bool] | None = None) -> tuple[
    BeliefGraph, dict[Belief, int], dict[Belief, int]
]:
    graph = reachable_beliefs(experiment)
    if terminal is None:
        def terminal(belief):
            return len(experiment.labels_at(belief)) == 1
    ranks, selected = rank_graph(graph, terminal)
    return graph, ranks, selected


def rank_graph(graph: BeliefGraph, terminal: Callable[[Belief], bool]) -> tuple[dict[Belief, int], dict[Belief, int]]:
    ranks = {belief: 0 for belief in graph if terminal(belief)}
    selected = {}
    rank = 1
    while True:
        newly_winning = {}
        for belief, actions in graph.items():
            if belief in ranks:
                continue
            for index, branches in enumerate(actions):
                if all(successor in ranks for successor in branches.values()):
                    newly_winning[belief] = index
                    break
        if not newly_winning:
            return ranks, selected
        ranks.update(dict.fromkeys(newly_winning, rank))
        selected.update(newly_winning)
        rank += 1


def shortest_fixed_probes(experiment: Experiment, *, terminal: Callable[[Belief], bool] | None = None) -> list[str] | None:
    if terminal is None:
        def terminal(belief):
            return len(experiment.labels_at(belief)) == 1
    initial = frozenset({experiment.initial})
    seen = {initial}
    pending = deque([(initial, [])])
    while pending:
        beliefs, prefix = pending.popleft()
        if all(terminal(belief) for belief in beliefs):
            return prefix
        for index, action in enumerate(experiment.actions):
            successors = frozenset(
                successor for belief in beliefs for successor in experiment.observe(belief, index).values()
            )
            if successors not in seen:
                seen.add(successors)
                pending.append((successors, [*prefix, action]))
    return None


def diagnose(experiment: Experiment) -> dict[str, Any]:
    graph, ranks, selected = adaptive_policy(experiment)
    runs = []
    if experiment.initial in ranks:
        for initial in sorted(experiment.initial):
            state, belief = initial, experiment.initial
            trace = []
            while ranks[belief] != 0:
                action = selected[belief]
                observation, state = experiment.transitions[state][action]
                belief = graph[belief][action][observation]
                trace.append({
                    "action": experiment.actions[action],
                    "observation": observation,
                    "possible_states": sorted(belief),
                })
            runs.append({
                "initial_state": initial,
                "trace": trace,
                "inferred_label": next(iter(experiment.labels_at(belief))),
            })

    return {
        "initial_states": sorted(experiment.initial),
        "target_labels": dict(sorted(experiment.labels.items())),
        "minimum_adaptive_probes": ranks.get(experiment.initial),
        "shortest_fixed_probes": shortest_fixed_probes(experiment),
        "reachable_beliefs": len(graph),
        "winning_beliefs": len(ranks),
        "adaptive_runs": runs,
    }

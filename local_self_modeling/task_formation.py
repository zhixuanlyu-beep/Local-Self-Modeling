"""Synthesize a model sufficient for action after a goal is revealed."""

from collections.abc import Callable
from dataclasses import dataclass

from .diagnosis import Belief, Experiment, adaptive_policy
from .evidence import EvidenceError, check_replay


@dataclass(frozen=True)
class Task:
    """A finite plant with state-changing probes and one subsequent task command."""

    plant: Experiment
    goals: tuple[str, ...]
    commands: tuple[str, ...]
    outcomes: dict[str, tuple[str | None, ...]]

    def __post_init__(self):
        if not self.goals:
            raise ValueError("at least one goal must be declared")
        for names in (self.plant.actions, self.goals, self.commands):
            if any(type(name) is not str for name in names) or len(set(names)) != len(names):
                raise ValueError("each menu must have distinct string names")
        states = self.plant.transitions.keys()
        if not self.plant.initial or not self.plant.initial <= states or states != self.outcomes.keys():
            raise ValueError("initial states and command outcomes must belong to the plant")
        if self.plant.labels.keys() != states:
            raise ValueError("every hidden state needs a structural label")
        for row in self.plant.transitions.values():
            if len(row) != len(self.plant.actions) or any(type(symbol) is not int or target not in states
                                                         for symbol, target in row):
                raise ValueError("each probe must define an integer observation and a known successor")
        for row in self.outcomes.values():
            if len(row) != len(self.commands) or any(value is not None and value not in self.goals for value in row):
                raise ValueError("each command must report a declared goal or failure")

    def common(self, belief: Belief, goal: str) -> tuple[str, ...]:
        return tuple(command for i, command in enumerate(self.commands)
                     if all(self.outcomes[state][i] == goal for state in belief))

    def ready(self, belief: Belief, goals: tuple[str, ...]) -> bool:
        return all(self.common(belief, goal) for goal in goals)

    def requested(self, goals: tuple[str, ...] | None) -> tuple[str, ...]:
        goals = self.goals if goals is None else tuple(goals)
        if not goals or len(set(goals)) != len(goals) or any(goal not in self.goals for goal in goals):
            raise ValueError("request a nonempty set of declared goals")
        return goals


def synthesize(task: Task, goals: tuple[str, ...] | None = None) -> dict:
    goals = task.requested(goals)
    graph, ranks, selected = adaptive_policy(task.plant, terminal=lambda belief: task.ready(belief, goals))
    certificate = []
    for belief in sorted(graph, key=sorted):
        rank = ranks.get(belief)
        model = None
        probe = None
        obstruction = None
        if rank is None:
            goal = next(goal for goal in goals if not task.common(belief, goal))
            obstruction = {
                "goal": goal,
                "blocking_states": {command: next(state for state in sorted(belief)
                                                   if task.outcomes[state][index] != goal)
                                    for index, command in enumerate(task.commands)},
                "defeating_observations": {name: next(symbol for symbol, after in branches.items() if after not in ranks)
                                           for name, branches in zip(task.plant.actions, graph[belief])},
            }
        elif rank == 0:
            model = {goal: task.common(belief, goal)[0] for goal in goals}
        else:
            probe = task.plant.actions[selected[belief]]
        certificate.append({"belief": sorted(belief), "rank": rank, "model": model,
                            "probe": probe, "obstruction": obstruction})
    return {"goals": list(goals), "initial_rank": ranks.get(task.plant.initial), "states": certificate}


def by_belief(certificate):
    return {frozenset(row["belief"]): row for row in certificate["states"]}


def form(task: Task, certificate: dict, probe: Callable[[str], int]) -> tuple[dict, list]:
    """Run an already checked policy using only probe names and observed signals."""
    states = by_belief(certificate)
    belief = task.plant.initial
    if states[belief]["rank"] is None:
        raise ValueError("the initial belief cannot guarantee formation")
    trace = []
    while states[belief]["rank"]:
        row = states[belief]
        action = row["probe"]
        index = task.plant.actions.index(action)
        signal = probe(action)
        after = task.plant.observe(belief, index).get(signal)
        if after is None or states[after]["rank"] is None or states[after]["rank"] >= row["rank"]:
            raise EvidenceError("the probe response did not follow the certified ranking")
        trace.append([action, signal, sorted(after)])
        belief = after
    return dict(states[belief]["model"]), trace


def reference_transitions(task):
    return reference_beliefs(task.plant, (task.plant.initial,))


def reference_beliefs(experiment, roots):
    """Reconstruct the reachable graph directly from the physical transition table."""
    pending = list(roots)
    result = {}
    while pending:
        belief = pending.pop()
        if belief in result:
            continue
        probes = {}
        for i, name in enumerate(experiment.actions):
            moves = [experiment.transitions[state][i] for state in belief]
            branches = {symbol: frozenset(after for seen, after in moves if seen == symbol)
                        for symbol in {observed for observed, _ in moves}}
            probes[name] = branches
            pending.extend(branches.values())
        result[belief] = probes
    return result


def verify_certificate(task: Task, certificate: dict, goals: tuple[str, ...] | None = None) -> None:
    """Check ranks and traps without running the policy solver."""
    goals = task.requested(goals)
    check_replay(certificate["goals"], list(goals), "certificate goal domain")
    states = by_belief(certificate)
    graph = reference_transitions(task)
    check_replay(len(states), len(certificate["states"]), "unique certified beliefs")
    check_replay(states.keys() == graph.keys(), True, "exact reachable graph coverage")
    for belief, row in states.items():
        check_replay(row["belief"], sorted(belief), "canonical belief")
        rank = row["rank"]
        if rank is not None and (type(rank) is not int or rank < 0):
            raise EvidenceError("ranks must be nonnegative integers or null")
    check_replay(certificate["initial_rank"], states[task.plant.initial]["rank"], "initial rank")

    for belief, row in states.items():
        success = {goal: {command for i, command in enumerate(task.commands)
                          if {task.outcomes[state][i] for state in belief} == {goal}} for goal in goals}
        check_replay(row["rank"] == 0, all(success.values()), "exact zero-rank stopping condition")
        if row["rank"] == 0:
            if type(row["model"]) is not dict:
                raise EvidenceError("a ready belief needs a goal-to-command table")
            check_replay(set(row["model"]), set(goals), "complete late-goal readout")
            for goal in goals:
                check_replay(row["model"][goal] in success[goal], True, "guaranteed command at frozen model")
            check_replay((row["probe"], row["obstruction"]), (None, None), "stop only")
            continue

        lengths = {}
        for probe, branches in graph[belief].items():
            after_ranks = [states[after]["rank"] for after in branches.values()]
            if None not in after_ranks:
                lengths[probe] = 1 + max(after_ranks)
        if row["rank"] is not None:
            if not lengths:
                raise EvidenceError("positive rank needs a winning probe")
            check_replay(row["rank"], min(lengths.values()), "minimum worst-case rank")
            check_replay(lengths.get(row["probe"]), row["rank"], "winning probe attains the rank")
            check_replay((row["model"], row["obstruction"]), (None, None), "continue only")
            continue

        check_replay((row["model"], row["probe"]), (None, None), "obstruction only")
        obstruction = row["obstruction"]
        if type(obstruction) is not dict:
            raise EvidenceError("a losing belief needs an obstruction certificate")
        goal = obstruction["goal"]
        check_replay(goal in goals and not success[goal], True, "a late goal lacks a safe command")
        blockers = obstruction["blocking_states"]
        check_replay(set(blockers), set(task.commands), "a counterstate for every command")
        for index, command in enumerate(task.commands):
            state = blockers[command]
            check_replay(state in belief and task.outcomes[state][index] != goal, True, "blocking state is genuine")
        replies = obstruction["defeating_observations"]
        check_replay(set(replies), set(task.plant.actions), "a losing branch for every probe")
        for probe, branches in graph[belief].items():
            signal = replies[probe]
            check_replay(type(signal) is int and signal in branches, True, "defeating observation is possible")
            check_replay(states[branches[signal]]["rank"], None, "obstruction stays inside the losing set")

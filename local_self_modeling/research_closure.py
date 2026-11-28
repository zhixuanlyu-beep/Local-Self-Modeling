"""Synthesize guaranteed knowledge from finite partially observed dynamics."""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class FiniteBody:
    commands: tuple[str, ...]
    initial: frozenset[str]
    answers: dict[str, str]
    transitions: dict[str, tuple[tuple[tuple[int, str], ...], ...]]

    def __post_init__(self):
        states = self.answers.keys()
        if not self.initial or not self.initial <= states or self.transitions.keys() != states:
            raise ValueError("initial states and transitions must share the query domain")
        if (not self.commands or any(type(command) is not str for command in self.commands)
                or len(set(self.commands)) != len(self.commands)):
            raise ValueError("declare a nonempty menu of distinct commands")
        if any(type(answer) is not str for answer in self.answers.values()):
            raise ValueError("query answers must be strings")
        for row in self.transitions.values():
            if len(row) != len(self.commands) or any(not choices for choices in row):
                raise ValueError("each physical state needs at least one result for each command")
            if any(type(signal) is not int or after not in states for choices in row for signal, after in choices):
                raise ValueError("physical transitions need integer receipts and declared successors")

    def observation(self, belief, command):
        branches = {}
        for state in sorted(belief):
            for signal, after in self.transitions[state][command]:
                branches.setdefault(signal, set()).add(after)
        return {signal: frozenset(after) for signal, after in sorted(branches.items())}

    def readout(self, belief):
        answers = {self.answers[state] for state in belief}
        return next(iter(answers)) if len(answers) == 1 else None


def belief_game(body, preserve=None):
    """Compile visible histories and, optionally, a physical preservation boundary."""
    graph, known, safe = {}, set(), set()
    pending = deque((body.initial,))
    while pending:
        belief = pending.popleft()
        if belief in graph:
            continue
        row = {}
        for command in range(len(body.commands)):
            row[command] = frozenset(body.observation(belief, command).values())
            pending.extend(row[command])
        graph[belief] = row
        if body.readout(belief) is not None:
            known.add(belief)
        if preserve is None or belief <= preserve:
            safe.add(belief)
    return graph, known, safe


def command_to(row, target):
    return next((command for command, outcomes in row.items() if outcomes <= target), None)


def predecessors(graph, target):
    return {state for state, row in graph.items() if command_to(row, target) is not None}


def safety_region(graph, allowed):
    region = set(allowed)
    while True:
        retained = region & predecessors(graph, region)
        if retained == region:
            return retained
        region = retained


def restrict_game(graph, region):
    return {state: {command: outcomes for command, outcomes in row.items() if outcomes <= region}
            for state, row in graph.items() if state in region}


def reach(graph, targets):
    """Map winning states to their first rank-decreasing command, or stop."""
    policy = dict.fromkeys(state for state in graph if state in targets)
    while True:
        additions = {}
        for state, row in graph.items():
            if state not in policy and (command := command_to(row, policy.keys())) is not None:
                additions[state] = command
        if not additions:
            return policy
        policy.update(additions)


def recurring_policy(graph, known):
    region = set(graph)
    while True:
        closed = restrict_game(graph, region)
        targets = known & predecessors(closed, region)
        policy = reach(closed, targets)
        if policy.keys() == region:
            for state in targets:
                policy[state] = command_to(graph[state], region)
            return policy
        region = set(policy)


def durable_policy(graph, known):
    previous = set()
    policy = {}
    while True:
        exits = predecessors(graph, previous)
        region = set(graph)
        while True:
            retained = exits | (known & predecessors(graph, region))
            if retained == region:
                break
            region = retained
        if region == previous:
            return policy
        for state in region - previous:
            target = previous if state in exits else region
            policy[state] = command_to(graph[state], target)
        previous = region


def knowledge_policies(graph, known, allowed=None):
    safe = safety_region(graph, graph if allowed is None else allowed)
    graph = restrict_game(graph, safe)
    known = known & safe
    invariant = safety_region(graph, known)
    always = {state: command_to(graph[state], invariant) for state in invariant}
    return {"first": reach(graph, known), "recurring": recurring_policy(graph, known),
            "durable": durable_policy(graph, known), "invariant": always,
            "reach_invariant": reach(graph, invariant)}


def bounded_blackout(graph, known, limit, allowed=None):
    """Find policies guaranteeing at most limit consecutive unknown boundaries."""
    if type(limit) is not int or limit < 0:
        raise ValueError("the blackout limit must be a nonnegative integer")
    allowed = graph.keys() if allowed is None else allowed
    counters = {state: (0,) if state in known else range(1, limit + 1) for state in graph if state in allowed}
    product = {}
    for state, counts in counters.items():
        for count in counts:
            row = {}
            for command, outcomes in graph[state].items():
                after = frozenset((target, 0 if target in known else count + 1) for target in outcomes)
                if all(target in counters and value in counters[target] for target, value in after):
                    row[command] = after
            product[state, count] = row
    region = safety_region(product, product)
    policy = {position: command_to(product[position], region) for position in region}
    starts = {state for state in graph if (state, 0 if state in known else 1) in region}
    return starts, policy


def causal_fixed_points(channel):
    """Exact preannounced bit forecasts for a response that consumes the forecast."""
    return tuple(prediction for prediction in (0, 1) if channel[prediction] == prediction)

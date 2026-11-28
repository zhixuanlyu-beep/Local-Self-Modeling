"""Monitor a body's current receipt profile when its rules can be rewritten."""

from collections import deque
from dataclasses import dataclass
from typing import NamedTuple

from .evidence import EvidenceError
from .task_passive import components, find_route, recurrent_components


HOLD = -1


class BodyState(NamedTuple):
    phase: int
    remaining: int
    mode: int


@dataclass(frozen=True)
class RevisionContract:
    profiles: tuple[tuple[int, ...], ...]
    schedule: tuple[int, ...]
    gap: int
    visibility: str

    def __post_init__(self):
        if not self.profiles or not self.profiles[0] or len(set(self.profiles)) != len(self.profiles):
            raise ValueError("declare distinct, nonempty receipt profiles")
        width = len(self.profiles[0])
        if any(len(row) != width or any(type(signal) is not int for signal in row) for row in self.profiles):
            raise ValueError("profiles must give an integer receipt for each command")
        if not self.schedule or any(type(command) is not int or not 0 <= command < width for command in self.schedule):
            raise ValueError("schedule must name declared commands")
        if type(self.gap) is not int or self.gap < 0:
            raise ValueError("the write gap must be a nonnegative integer")
        if self.visibility not in {"static", "silent", "marker", "value"}:
            raise ValueError("unknown write visibility")

    def initial(self):
        return tuple(BodyState(0, 0, mode) for mode in range(len(self.profiles)))

    def physical_steps(self, state):
        phase = (state.phase + 1) % len(self.schedule)
        yield HOLD, BodyState(phase, max(0, state.remaining - 1), state.mode)
        if self.visibility != "static" and state.remaining == 0:
            for mode in range(len(self.profiles)):
                yield mode, BodyState(phase, self.gap, mode)

    def observation(self, state, write):
        command = self.schedule[state.phase]
        notice = HOLD
        if self.visibility == "marker":
            notice = int(write != HOLD)
        elif self.visibility == "value":
            notice = write
        return command, self.profiles[state.mode][command], notice


def observer_branches(contract, belief):
    branches = {}
    for state in belief:
        for write, successor in contract.physical_steps(state):
            observation = contract.observation(state, write)
            branches.setdefault(observation, set()).add(successor)
    return {signal: tuple(sorted(states)) for signal, states in branches.items()}


def current_profile(contract, belief):
    """Return a profile only when every compatible body has the same current rule."""
    mode = belief[0].mode
    if all(state.mode == mode for state in belief):
        return contract.profiles[mode]
    return None


class RevisionObserver:
    def __init__(self, contract):
        self.contract = contract
        self.belief = contract.initial()

    def observe(self, observation):
        after = observer_branches(self.contract, self.belief).get(observation)
        if after is None:
            raise EvidenceError("receipt contradicts the rewrite contract")
        self.belief = after
        return current_profile(self.contract, after)


def observation_product(contract):
    belief = contract.initial()
    roots = tuple((state, belief) for state in belief)
    graph, branches = {}, {}
    pending = deque(roots)
    while pending:
        node = pending.popleft()
        if node in graph:
            continue
        actual, belief = node
        if belief not in branches:
            branches[belief] = observer_branches(contract, belief)
        edges = []
        for write, successor in contract.physical_steps(actual):
            after = successor, branches[belief][contract.observation(actual, write)]
            edges.append((write, after))
            pending.append(after)
        graph[node] = tuple(edges)
    return roots, graph


def restrict_graph(graph, allowed, *, quiet=False):
    return {node: tuple((write, after) for write, after in graph[node] if after in allowed and
                        (not quiet or write == HOLD)) for node in graph if node in allowed}


def ambiguous_cycle(graph, ambiguous):
    groups, finished = components(graph)
    for group, _ in recurrent_components(graph, groups):
        bad = group & ambiguous
        if bad:
            anchor = min(bad)
            write, after = next((label, node) for label, node in graph[anchor] if node in group)
            loop = [write, *find_route(graph, (after,), {anchor}, group)[1]]
            return (anchor, loop), finished
    return None, finished


def prefix_to(graph, roots, anchor):
    root, word, _ = find_route(graph, roots, {anchor})
    return {"initial_mode": root[0].mode, "prefix": word}


def revision_bounds(graph, roots, ambiguous, *, quiet):
    restricted = restrict_graph(graph, graph, quiet=True) if quiet else graph
    recurrent, _ = ambiguous_cycle(restricted, ambiguous)
    durability = None
    if recurrent is not None:
        anchor, loop = recurrent
        durability = {**prefix_to(graph, roots, anchor), "loop": loop}

    blackout_graph = restrict_graph(restricted, ambiguous)
    cycle, finished = ambiguous_cycle(blackout_graph, ambiguous)
    if cycle is not None:
        anchor, loop = cycle
        blackout = {**prefix_to(graph, roots, anchor), "loop": loop}
        maximum = None
    elif not blackout_graph:
        maximum, blackout = 0, None
    else:
        ranks = {}
        for node in finished:
            ranks[node] = 1 + max((ranks[after] for _, after in blackout_graph[node]), default=0)
        anchor = max(blackout_graph, key=ranks.__getitem__)
        maximum = ranks[anchor]
        node, tail = anchor, []
        while blackout_graph[node]:
            write, node = max(blackout_graph[node], key=lambda edge: ranks[edge[1]])
            tail.append(write)
        blackout = {**prefix_to(graph, roots, anchor), "tail": tail}
    return {"eventual_always_known": durability is None, "max_blackout": maximum,
            "durability_failure": durability, "blackout_witness": blackout}


def analyze_revision(contract):
    roots, graph = observation_product(contract)
    ambiguous = {node for node in graph if current_profile(contract, node[1]) is None}
    return {"reachable_pairs": len(graph), "any_run": revision_bounds(graph, roots, ambiguous, quiet=False),
            "after_last_write": revision_bounds(graph, roots, ambiguous, quiet=True)}

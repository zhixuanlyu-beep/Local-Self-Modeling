"""Exact passive self-model formation under a finite ambient command schedule."""

from collections import deque
from dataclasses import dataclass
from itertools import combinations

from .evidence import EvidenceError
from .task_live import LiveLearner


@dataclass(frozen=True)
class CommandSchedule:
    commands: tuple[str, ...]
    transitions: tuple[tuple[int | None, ...], ...]
    start: int = 0

    def __post_init__(self):
        size = len(self.transitions)
        if (not self.commands or any(type(command) is not str for command in self.commands)
                or len(set(self.commands)) != len(self.commands)):
            raise ValueError("a schedule requires a distinct command menu")
        if type(self.start) is not int or not 0 <= self.start < size:
            raise ValueError("invalid initial schedule node")
        for row in self.transitions:
            if len(row) != len(self.commands) or any(after is not None and
                    (type(after) is not int or not 0 <= after < size) for after in row):
                raise ValueError("schedule edges must use declared commands and nodes")

    def graph(self):
        return {node: tuple((i, after) for i, after in enumerate(row) if after is not None)
                for node, row in enumerate(self.transitions)}


def reverse_edges(graph):
    reverse = {node: [] for node in graph}
    for node, edges in graph.items():
        for _, successor in edges:
            reverse[successor].append(node)
    return reverse


def backward_reachable(reverse, roots, allowed):
    reached = set(roots)
    pending = list(reached)
    while pending:
        node = pending.pop()
        for before in reverse[node]:
            if before in allowed and before not in reached:
                reached.add(before)
                pending.append(before)
    return reached


def components(graph):
    """Give strongly connected components and successor-first DFS finish order."""
    seen, finished = set(), []
    for root in graph:
        if root in seen:
            continue
        seen.add(root)
        stack = [(root, iter(graph[root]))]
        while stack:
            node, edges = stack[-1]
            edge = next(edges, None)
            if edge is None:
                finished.append(node)
                stack.pop()
                continue
            _, successor = edge
            if successor not in seen:
                seen.add(successor)
                stack.append((successor, iter(graph[successor])))

    reverse, unassigned = reverse_edges(graph), set(graph)
    result = []
    for node in reversed(finished):
        if node in unassigned:
            group = backward_reachable(reverse, (node,), unassigned)
            unassigned.difference_update(group)
            result.append(group)
    return result, finished


def internal_labels(graph, group):
    return {command for node in group for command, after in graph[node] if after in group}


def recurrent_components(graph, groups):
    return [(group, labels) for group in groups if (labels := internal_labels(graph, group))]


def find_route(graph, roots, targets, allowed=None):
    """Give (start, command word, target) for a shortest directed route."""
    pending = deque(roots)
    previous = dict.fromkeys(pending)
    while pending:
        node = pending.popleft()
        if node in targets:
            end, prefix = node, []
            while previous[node] is not None:
                node, command = previous[node]
                prefix.append(command)
            return node, list(reversed(prefix)), end
        for command, after in graph[node]:
            if after not in previous and (allowed is None or after in allowed):
                previous[after] = (node, command)
                pending.append(after)
    raise ValueError("requested witness route is unreachable")


def lasso(graph, roots, groups, required):
    by_node = {node: group for group in groups for node in group}
    root, prefix, anchor = find_route(graph, roots, by_node)
    group = by_node[anchor]
    edges = sorted((command, before, after) for before in group for command, after in graph[before] if after in group)
    labels = sorted(required) if required else [edges[0][0]]
    loop, current = [], anchor
    for label in labels:
        command, before, after = next(edge for edge in edges if edge[0] == label)
        loop.extend(find_route(graph, (current,), {before}, group)[1])
        loop.append(command)
        current = after
    loop.extend(find_route(graph, (current,), {anchor}, group)[1])
    return {"root": root, "prefix": prefix, "anchor": anchor, "loop": loop}


def ambiguity_graph(family, schedule, live):
    roots = tuple((left, right, schedule.start) for left, right in combinations(sorted(family.starts), 2))
    graph, pending = {}, deque(roots)
    schedule_graph = schedule.graph()
    while pending:
        node = pending.popleft()
        if node in graph:
            continue
        left, right, location = node
        edges = []
        for command, following in schedule_graph[location]:
            if following not in live:
                continue
            a, a_after = family.transitions[left][command]
            b, b_after = family.transitions[right][command]
            if a == b and a_after != b_after:
                first, second = sorted((a_after, b_after))
                after = (first, second, following)
                edges.append((command, after))
                pending.append(after)
        graph[node] = tuple(edges)
    return roots, graph


def exact_deadline(graph, roots, finished):
    if not roots:
        return 0, None
    lengths = {}
    for node in finished:
        lengths[node] = 1 + max((lengths[after] for _, after in graph[node]), default=0)
    root = max(roots, key=lengths.__getitem__)
    node, prefix = root, []
    while graph[node]:
        command, node = max(graph[node], key=lambda edge: lengths[edge[1]])
        prefix.append(command)
    return lengths[root], {"root": root, "prefix": prefix, "end": node}


def analyze_passive(family, schedule, recurring=()):
    """Classify exact deadline, unbounded eventual formation, or a fair failure."""
    if family.commands != schedule.commands:
        raise ValueError("observer and schedule must share the command menu")
    required = {schedule.commands.index(command) for command in recurring}
    schedule_graph = schedule.graph()
    schedule_groups, _ = components(schedule_graph)
    fair = [group for group, labels in recurrent_components(schedule_graph, schedule_groups) if required <= labels]
    fair_nodes = set().union(*fair)
    live = backward_reachable(reverse_edges(schedule_graph), fair_nodes, schedule_graph)
    if schedule.start not in live:
        return {"status": "no_fair_run", "deadline": None, "witness": None}

    roots, graph = ambiguity_graph(family, schedule, live)
    groups, finished = components(graph)
    cycles = recurrent_components(graph, groups)
    fair_cycles = [group for group, labels in cycles if required <= labels]
    if fair_cycles:
        witness = lasso(graph, roots, fair_cycles, required)
        return {"status": "fair_ambiguity", "deadline": None, "witness": witness}
    if cycles:
        witness = lasso(graph, roots, [group for group, _ in cycles], set())
        witness["fair_extension"] = lasso(schedule_graph, (witness["anchor"][2],), fair, required)
        return {"status": "eventual_unbounded", "deadline": None, "witness": witness}
    deadline, witness = exact_deadline(graph, roots, finished)
    return {"status": "bounded", "deadline": deadline, "witness": witness}


def observe_passively(family, schedule, stream):
    """Freeze a model at the first unique current class in an ambient stream."""
    if family.commands != schedule.commands:
        raise ValueError("observer and schedule must share the command menu")
    learner = LiveLearner(family)
    current, node, trace = family.starts, schedule.start, []
    if len(current) == 1:
        return family.model_at(next(iter(current))), trace
    for command, receipt in stream:
        index = schedule.commands.index(command)
        successor = schedule.transitions[node][index]
        if successor is None:
            raise EvidenceError("ambient command violates the declared schedule")
        node = successor
        current = learner.advance(current, command, receipt)
        trace.append((command, receipt, len(current)))
        if len(current) == 1:
            return family.model_at(next(iter(current))), trace
    return None, trace

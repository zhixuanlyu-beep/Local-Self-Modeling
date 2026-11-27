"""Local message steps over a growing, ordered chain of records."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from random import Random


@dataclass
class Record:
    key: int
    next: "Record | None" = None
    zero: int = 0
    one: int = 0
    erased: int = 0


@dataclass
class Message:
    key: int
    bit: int | None
    cursor: Record


class RecordGraph:
    def __init__(self, observations, *, grow=True):
        self.root = Record(-1)
        self.pending = {
            index: Message(key, bit, self.root)
            for index, (key, bit) in enumerate(observations)
        }
        self.grow = grow
        self.ready = False
        self.trace = []

    def step(self, token):
        if token == -1:
            if self.pending or self.ready:
                raise ValueError("readiness requires all observation acknowledgments")
            self.ready = True
        else:
            message = self.pending[token]
            neighbor = message.cursor.next
            if neighbor is not None and neighbor.key < message.key:
                message.cursor = neighbor
            else:
                if neighbor is None or neighbor.key != message.key:
                    if self.grow:
                        neighbor = Record(message.key, next=neighbor)
                        message.cursor.next = neighbor
                    else:
                        neighbor = None
                if neighbor is not None:
                    if message.bit is None:
                        neighbor.erased += 1
                    elif message.bit == 0:
                        neighbor.zero += 1
                    else:
                        neighbor.one += 1
                del self.pending[token]
        self.trace.append(token)

    def records(self):
        current = self.root.next
        while current is not None:
            yield current
            current = current.next

    def frozen(self):
        if not self.ready:
            raise ValueError("read before readiness")
        return tuple((record.key, record.zero, record.one, record.erased) for record in self.records())

    def identity(self):
        records = tuple((r.key, r.zero, r.one, r.erased) for r in self.records())
        cursors = tuple((token, m.cursor.key) for token, m in self.pending.items())
        return records, cursors, self.ready


def run_graph(observations, schedule, *, grow=True):
    graph = RecordGraph(observations, grow=grow)
    random = Random(int(schedule.split(":")[1])) if schedule.startswith("seed:") else None
    while graph.pending:
        if random is not None:
            token = random.choice(tuple(graph.pending))
        else:
            token = next(iter(graph.pending) if schedule == "fifo" else reversed(graph.pending))
        graph.step(token)
    graph.step(-1)
    return graph


def decode(records, keys, flips, erasures):
    """Project the feasible-table set onto individual records."""
    if sum(row[3] for row in records) > erasures:
        return (None,) * keys
    minimum = sum(min(zero, one) for _, zero, one, _ in records)
    if minimum > flips:
        return (None,) * keys
    bits = [None] * keys
    for key, zero, one, _ in records:
        other_cost = minimum - min(zero, one)
        if other_cost + one > flips:
            bits[key] = 1
        elif other_cost + zero > flips:
            bits[key] = 0
    return tuple(bits)


def explore_graph(observations, limits):
    initial = RecordGraph(observations)
    pending = deque([initial])
    visited = {initial.identity()}
    terminals = {}
    transitions = 0
    while pending:
        graph = pending.popleft()
        if graph.ready:
            terminals.setdefault(graph.frozen(), graph.trace)
            continue
        for token in tuple(graph.pending) or (-1,):
            if transitions == limits["max_transitions"]:
                return {"status": "incomplete", "states": len(visited), "transitions": transitions}
            next_graph = deepcopy(graph)
            next_graph.step(token)
            transitions += 1
            identity = next_graph.identity()
            if identity not in visited:
                if len(visited) == limits["max_states"]:
                    return {"status": "incomplete", "states": len(visited), "transitions": transitions}
                visited.add(identity)
                pending.append(next_graph)
    return {
        "status": "complete",
        "states": len(visited),
        "transitions": transitions,
        "terminals": [{"records": rows, "trace": trace} for rows, trace in sorted(terminals.items())],
    }

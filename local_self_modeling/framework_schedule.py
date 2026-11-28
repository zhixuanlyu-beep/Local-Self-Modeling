"""Explore every enabled rewrite within one physical episode."""

from collections import deque
from copy import deepcopy

from .framework import Assembly, BITS, BodyEpisode, Memory


class EpisodeGraph:
    def __init__(self, profile, candidate, context):
        self.assembly = Assembly(candidate)
        self.body = BodyEpisode(profile, context)
        self.wiring = self.memory = self.signal = self.target = None
        self.receipts = {}

    def enabled(self):
        if self.wiring is None:
            return tuple(("bind", name) for name in self.assembly.enabled()) or (("seal", None),)
        if self.memory.pending:
            return tuple(("store", latch) for latch in sorted(self.memory.pending))
        if self.body.phase < 2:
            return (("pulse", None),)
        if self.signal is None:
            return (("commit", None),)
        if self.target is None:
            return (("goal", None),)
        return tuple(("trial", route) for route in BITS if route not in self.receipts)

    def step(self, transition):
        if transition not in self.enabled():
            raise ValueError("inactive local transition")
        name, port = transition
        if name == "bind":
            self.assembly.bind(port)
        elif name == "seal":
            self.wiring = self.assembly.close()
            self.memory = Memory(self.wiring)
        elif name == "store":
            self.memory.write(port)
        elif name == "pulse":
            self.memory.receive(self.body.pulse(self.wiring.sensor))
        elif name == "commit":
            self.signal = self.body.commit(self.wiring, self.memory)
        elif name == "goal":
            self.target = self.body.reveal(self.signal)
        else:
            self.receipts[port] = self.body.act(port).outcome

    def key(self):
        bank = None if self.memory is None else (
            tuple(self.memory.values), self.memory.inbox, tuple(sorted(self.memory.pending)),
        )
        return (tuple(sorted(self.assembly.ports.items())), bank, self.body.phase, self.signal,
                self.target, tuple(sorted(self.receipts.items())))

    def rank(self):
        stores_pending = 0 if self.memory is None else len(self.memory.pending)
        return (15 - len(self.assembly.ports) - (self.wiring is not None) - 3 * self.body.phase
                + stores_pending - (self.signal is not None) - (self.target is not None) - len(self.receipts))


def explore(profile, candidate, context, limits):
    initial = EpisodeGraph(profile, candidate, context)
    queue = deque([(initial, [])])
    keys = {initial.key()}
    edges = 0
    terminals = []
    while queue:
        graph, trace = queue.popleft()
        enabled = graph.enabled()
        if not enabled:
            if graph.rank() != 0:
                raise ValueError("local rewrite graph ended before readiness")
            terminals.append({"signal": graph.signal.bit,
                              "outcomes": [graph.receipts[route] for route in BITS], "trace": trace})
        for operation in enabled:
            if edges == limits["max_transitions"]:
                return {"status": "incomplete", "states": len(keys), "transitions": edges}
            following = deepcopy(graph)
            following.step(operation)
            if following.rank() != graph.rank() - 1:
                raise ValueError("local rewrite failed the progress rank")
            edges += 1
            key = following.key()
            if key not in keys:
                if len(keys) == limits["max_states"]:
                    return {"status": "incomplete", "states": len(keys), "transitions": edges}
                keys.add(key)
                queue.append((following, [*trace, list(operation)]))
    return {"status": "complete", "states": len(keys), "transitions": edges, "terminals": terminals}

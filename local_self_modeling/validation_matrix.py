"""Declared inputs, local plant ports and compact observations for validation."""

from dataclasses import dataclass
from itertools import product

from .record_graph import decode, run_graph


EDGES = ((0, 1), (0, 2), (1, 2))
TABLES = tuple(product((0, 1), repeat=4))
GRAPHS = tuple(product((0, 1), repeat=3))
WORDS = tuple(word for length in (2, 3, 4) for word in product((0, 1), repeat=length))
DONORS = ((1, 0, 1, 0), (0, 1, 0, 1))


@dataclass(frozen=True)
class Trial:
    kind: str
    world: tuple
    initial: int | None = None
    repetitions: int = 1
    flips: int = 0
    erasures: int = 0
    flipped: int = -1
    erased: int = -1
    schedule: str = "fifo"
    control: str = "intact"

    @property
    def keys(self):
        return 1 if self.kind == "boundary" else len(self.world)

    def identity(self):
        return [self.kind, list(self.world), self.initial, self.repetitions, self.flips,
                self.erasures, self.flipped, self.erased, self.schedule, self.control]


def fault_positions(length, flips, erasures):
    flip_positions = range(-1, length) if flips else (-1,)
    erase_positions = range(-1, length) if erasures else (-1,)
    for flipped in flip_positions:
        for erased in erase_positions:
            if flipped < 0 or flipped != erased:
                yield flipped, erased


def trials(plan):
    systems = [("transition", table, initial) for table in TABLES for initial in (0, 1)]
    systems += [("topology", graph, None) for graph in GRAPHS]
    for kind, world, initial in systems:
        for repetitions in plan["repetitions"]:
            for flips, erasures in plan["noise_budgets"]:
                for flipped, erased in fault_positions(len(world) * repetitions, flips, erasures):
                    yield Trial(kind, world, initial, repetitions, flips, erasures, flipped, erased)
            for schedule in plan["schedules"][1:]:
                yield Trial(kind, world, initial, repetitions, schedule=schedule)
    for graph in GRAPHS:
        yield Trial("boundary", graph)
    for table in TABLES:
        for initial in (0, 1):
            for control in plan["controls"]:
                if control != "swapped_model" or table in DONORS:
                    yield Trial("transition", table, initial, control=control)


class TransitionPlant:
    def __init__(self, table, initial):
        self._rows = (table[:2], table[2:])
        self.state = initial

    def reset(self, state):
        self.state = state

    def act(self, action):
        self.state = self._rows[self.state][action]
        return self.state


class PulsePlant:
    def __init__(self, wiring):
        self._edges = [edge for edge, present in zip(EDGES, wiring) if present]

    def tick(self, active):
        return {end for start, end in self._edges if start in active}

    def probe(self, key, boundary):
        if boundary:
            one_hop = self.tick({0})
            return int(2 in one_hop or 2 in self.tick(one_hop))
        start, end = EDGES[key]
        return int(end in self.tick({start}))


def observations(trial):
    if trial.kind == "transition":
        plant = TransitionPlant(trial.world, trial.initial)

        def probe(key):
            state, action = divmod(key, 2)
            plant.reset(state)
            return plant.act(action)
    else:
        plant = PulsePlant(trial.world)

        def probe(key):
            return plant.probe(key, trial.kind == "boundary")

    messages = []
    for key in range(trial.keys):
        for _ in range(trial.repetitions):
            bit = probe(key)
            index = len(messages)
            if index == trial.erased or trial.control == "blocked_observation":
                bit = None
            elif index == trial.flipped:
                bit ^= 1
            messages.append((key, bit))
    return messages


def forecast(model, initial, word):
    state = initial
    for action in word:
        state = model[2 * state + action]
        if state is None:
            break
    return state


def control_run(trial, model):
    plant = TransitionPlant(trial.world, trial.initial)
    goal = 1 - trial.initial
    observed = trial.initial
    actions, states = [], [observed]
    for remaining in (2, 1):
        if trial.control == "cut_feedback":
            action = 0
        else:
            winning = next((word for word in product((0, 1), repeat=remaining)
                            if forecast(model, observed, word) == goal), None)
            if winning is None:
                break
            action = winning[0]
        actions.append(action)
        observed = plant.act(action)
        states.append(observed)
    return [actions, states, len(actions) == 2 and observed == goal]


def evaluate(trial):
    graph = run_graph(observations(trial), trial.schedule, grow=trial.control != "no_growth")
    records = graph.frozen()
    model = decode(records, trial.keys, trial.flips, trial.erasures)
    predictions = None
    control = None
    if trial.kind == "transition":
        predictions = "".join(
            "?" if value is None else str(value)
            for start in (0, 1)
            for word in WORDS
            for value in (forecast(model, start, word),)
        )
        control_model = model
        if trial.control == "swapped_model":
            donor = DONORS[1 - DONORS.index(trial.world)]
            replacement = Trial("transition", donor, trial.initial)
            replacement_graph = run_graph(observations(replacement), "fifo")
            control_model = decode(replacement_graph.frozen(), trial.keys, 0, 0)
        control = control_run(trial, control_model)
    return {"case": trial.identity(), "trace": graph.trace, "records": [list(row) for row in records],
            "model": list(model), "predictions": predictions, "control": control}

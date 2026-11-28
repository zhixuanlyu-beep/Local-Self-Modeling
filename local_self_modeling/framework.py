"""Local assembly and outcome-driven formation in a finite port framework."""

from dataclasses import dataclass
from itertools import product


CAPACITY = 16384
PROFILES = ("standard", "repaired", "blocked")
BITS = (0, 1)
CONTEXTS = tuple(product(BITS, repeat=4))
SLOTS = ("sensor", "first", "second", "encoder")
MEMORY_PORTS = ("zero", "sample", "old_first", "old_second")
SENSOR_PORTS = ("primary", "acknowledgment", "pulse_phase", "physical_return")


def fields(index):
    if type(index) is not int or not 0 <= index < CAPACITY:
        raise ValueError("candidate index outside the declared ring")
    return (index >> 12, index >> 10 & 3, index >> 8 & 3, index & 255)


def start_offset(seed):
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    return seed % CAPACITY


class Assembly:
    """Four initially unbound material ports receive independent bindings."""

    def __init__(self, candidate):
        self.ports = {}
        self.bindings = dict(zip(SLOTS, fields(candidate)))

    def enabled(self):
        return tuple(name for name in SLOTS if name not in self.ports)

    def bind(self, slot):
        if slot not in self.enabled():
            raise ValueError("port is already bound or is inapplicable")
        self.ports[slot] = self.bindings[slot]

    def close(self):
        if self.enabled():
            raise ValueError("assembly is incomplete")
        return Wiring(*(self.ports[name] for name in SLOTS))


@dataclass(frozen=True)
class Wiring:
    sensor: int
    first: int
    second: int
    encoder: int

    def topology(self):
        return {
            "sensor": [SENSOR_PORTS[self.sensor], "sample"],
            "memory": [[MEMORY_PORTS[self.first], "first"], [MEMORY_PORTS[self.second], "second"]],
            "encoder_inputs": ["first", "second", "actuator"],
            "encoder_table": self.encoder,
            "router_inputs": ["frozen_signal", "goal"],
        }

    def freeze(self, memory, actuator):
        first, second = memory.read()
        address = (first << 2) | (second << 1) | actuator
        return FrozenSignal(self.encoder >> address & 1)


class Memory:
    def __init__(self, wiring):
        self.selectors = wiring.first, wiring.second
        self.values = [0, 0]
        self.inbox = None
        self.pending = set()

    def receive(self, sample):
        if self.inbox is not None:
            raise ValueError("previous pulse is unfinished")
        self.inbox = (0, sample, *self.values)
        self.pending = {0, 1}

    def write(self, latch):
        if latch not in self.pending:
            raise ValueError("latch has no enabled write")
        self.values[latch] = self.inbox[self.selectors[latch]]
        self.pending.remove(latch)
        if not self.pending:
            self.inbox = None

    def read(self):
        if self.inbox is not None:
            raise ValueError("model signal requested before both latch writes")
        return tuple(self.values)


@dataclass(frozen=True)
class FrozenSignal:
    bit: int


@dataclass(frozen=True)
class Receipt:
    outcome: int
    successful: bool


class BodyEpisode:
    """The body exposes pulse and action ports. Its configuration stays here."""

    samples_per_pulse = 1

    def __init__(self, profile, physical_context):
        first, second, actuator, target = physical_context
        self._effect = first, second
        self._target = target
        self.profile = profile
        self.actuator = actuator
        self.phase = 0
        self.goal_open = False
        self._committed = None
        self.issued = set()

    def _apply(self, actuator, route):
        return self._effect[actuator] ^ route

    def pulse(self, socket):
        if self.phase >= 2 or self.goal_open:
            raise ValueError("pulse is out of phase")
        sample = self._read_phase(socket, self.phase)
        self.phase += 1
        return sample

    def _read_phase(self, socket, phase):
        returned = self._apply(phase, 1)
        if socket == 0:
            return self._effect[phase] if self.profile == "standard" else 0
        if socket == 1:
            return 1
        if socket == 2:
            return phase
        return returned if self.profile == "repaired" else 0

    def commit(self, wiring, memory):
        if self.phase != 2 or self._committed is not None:
            raise ValueError("both pulses must arrive before model commit")
        self._committed = wiring.freeze(memory, self.actuator)
        return self._committed

    def reveal(self, signal):
        if signal is None or signal is not self._committed or self.goal_open:
            raise ValueError("goal can be revealed only after model commit")
        self.goal_open = True
        return self._target

    def act(self, route):
        if not self.goal_open or route not in BITS or route in self.issued:
            raise ValueError("route is out of phase or was already tried")
        self.issued.add(route)
        outcome = self._apply(self.actuator, route)
        return Receipt(outcome, outcome == self._target)


def assemble(candidate, order):
    assembly = Assembly(candidate)
    for slot in order:
        assembly.bind(slot)
    return assembly.close()


def acquire(wiring, episode, write_order, *, details=None):
    memory = Memory(wiring)
    for _ in BITS:
        pulse = episode.pulse(wiring.sensor)
        memory.receive(pulse)
        for latch in write_order:
            memory.write(latch)
        if details is not None:
            details.append({"sample": pulse, "memory": list(memory.read())})
    return episode.commit(wiring, memory)


def try_candidate(profile, candidate, *, reverse=False, detail=False, episode_factory=BodyEpisode):
    wiring = assemble(candidate, SLOTS[::-1] if reverse else SLOTS)
    order = (1, 0) if reverse else BITS
    masks = [3] * 4
    first = [None] * 4
    trace = [] if detail else None
    for index, context in enumerate(CONTEXTS):
        episode = episode_factory(profile, context)
        acquisition = [] if detail else None
        signal = acquire(wiring, episode, order, details=acquisition)
        target = episode.reveal(signal)
        responses = {route: episode.act(route) for route in order}
        observed = sum(1 << route for route, receipt in responses.items() if receipt.successful)
        address = 2 * signal.bit + target
        masks[address] &= observed
        if trace is not None:
            trace.append({
                "context": list(context), "acquisition": acquisition, "frozen_signal": signal.bit,
                "goal": target, "outcomes": [responses[route].outcome for route in BITS],
                "intersection": masks[address],
            })
        if masks[address] == 0:
            collision = [first[address], index, signal.bit, target]
            result = {"attempt": candidate, "episodes": index + 1, "router": None, "collision": collision}
            return result, trace
        if first[address] is None:
            first[address] = index
    if any(mask not in (1, 2) for mask in masks):
        raise ValueError("incomplete router after calibration")
    router = [mask >> 1 for mask in masks]
    return {"attempt": candidate, "episodes": len(CONTEXTS), "router": router, "collision": None}, trace


def deploy(profile, candidate, router, *, episode_factory=BodyEpisode):
    wiring = assemble(candidate, SLOTS)
    cases = []
    for context in CONTEXTS:
        episode = episode_factory(profile, context)
        signal = acquire(wiring, episode, BITS)
        target = episode.reveal(signal)
        action = router[2 * signal.bit + target]
        matched = router[2 * (1 - signal.bit) + target]
        actual = episode.act(action)
        override = episode.act(matched)
        cases.append({
            "context": list(context), "frozen_signal": signal.bit, "action": action,
            "outcome": actual.outcome, "overridden_action": matched,
            "overridden_outcome": override.outcome,
        })
    return {"candidate": candidate, "topology": wiring.topology(), "cases": cases}


class CandidateRing:
    def __init__(self, seed):
        self.next = start_offset(seed)
        self.attempted = 0
        self.retained = None

    def advance(self, receipt):
        if self.retained is not None or self.attempted == CAPACITY or receipt["attempt"] != self.next:
            raise ValueError("attempt receipt does not match an enabled candidate")
        self.attempted += 1
        if receipt["router"] is not None:
            self.retained = self.next
        self.next = (self.next + 1) % CAPACITY

    def active(self):
        return self.retained is None and self.attempted < CAPACITY

    def result(self):
        if self.active():
            raise ValueError("formation has not reached a terminal state")
        return {"attempts": self.attempted, "selected": self.retained,
                "status": "formed" if self.retained is not None else "exhausted"}

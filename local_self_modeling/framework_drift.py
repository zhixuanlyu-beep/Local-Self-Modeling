"""Retry a retained controller against versioned physical measurements."""

from collections import defaultdict
from dataclasses import dataclass
from threading import Lock

from .framework import BodyEpisode, Memory
from .framework_noise import ACQUISITION_SIZE, FRAME_SIZE, SampleFrame


SEAL = ACQUISITION_SIZE
ACT = SEAL + 1
MAX_ATTEMPTS = 3


@dataclass(frozen=True)
class Revision:
    attempt: int
    boundary: int
    body: tuple[int, int]


@dataclass(frozen=True)
class VersionedSignal:
    generation: int
    bit: int


class VersionedBody:
    """Physical service that co-observes a tag and conditionally executes."""

    def __init__(self, profile, context):
        self.profile = profile
        self._effect = context[:2]
        self.actuator, self._target = context[2:]
        self._episode = BodyEpisode(profile, context)
        self.generation = 0
        self.fired = False
        self._frozen = None
        self._sampled = None
        self._lock = Lock()

    def capture(self):
        with self._lock:
            if self.fired:
                raise ValueError("request already fired")
            self._sampled = set()
            self._frozen = None
            return self.generation

    def revise(self, body):
        with self._lock:
            if body == self._effect:
                raise ValueError("revision must change the body")
            self._effect = body
            self._episode = BodyEpisode(self.profile, (*body, self.actuator, self._target))
            self.generation += 1
            self._frozen = None
            if self._sampled is not None:
                self._sampled.clear()

    def tagged_sample(self, socket, position):
        with self._lock:
            if (self._sampled is None or self._frozen is not None
                    or not 0 <= position < ACQUISITION_SIZE or position in self._sampled):
                raise ValueError("sample is out of phase or has a repeated position")
            self._sampled.add(position)
            return self.generation, self._episode._read_phase(socket, position // FRAME_SIZE)

    def seal(self, expected, wiring, memory):
        with self._lock:
            if self.generation != expected:
                return None
            if self._sampled is None or len(self._sampled) != ACQUISITION_SIZE or self._frozen is not None:
                raise ValueError("target requires a completed acquisition")
            self._frozen = VersionedSignal(expected, wiring.freeze(memory, self.actuator).bit)
            return self._frozen, self._target

    def fire(self, signal, command):
        # A single body transition: compare the generation and actuate together.
        with self._lock:
            if self.fired:
                raise ValueError("request already fired")
            if signal is None or signal.generation != self.generation or signal is not self._frozen:
                return None
            outcome = self._episode._apply(self.actuator, command)
            self.fired = True
            return outcome


def control(profile, context, wiring, router, revisions, fault, *, override=False):
    body = VersionedBody(profile, context)
    by_boundary = defaultdict(list)
    for event in revisions:
        by_boundary[event.attempt, event.boundary].append(event.body)

    def advance(attempt, boundary):
        for following in by_boundary[attempt, boundary]:
            body.revise(following)

    history = []
    for attempt in range(MAX_ATTEMPTS):
        start = body.capture()
        memory = Memory(wiring)
        frame = SampleFrame()
        pulses = 0
        for position in range(ACQUISITION_SIZE):
            advance(attempt, position)
            generation, raw = body.tagged_sample(wiring.sensor, position)
            pulses += 1
            if generation != start:
                history.append([start, generation, position, pulses, None, None])
                break
            slot = position % FRAME_SIZE
            frame.receive(slot, fault.deliver(position, raw))
            if slot == FRAME_SIZE - 1:
                memory.receive(frame.close())
                memory.write(0)
                memory.write(1)
                frame = SampleFrame()
        else:
            advance(attempt, SEAL)
            committed = body.seal(start, wiring, memory)
            if committed is None:
                history.append([start, body.generation, SEAL, pulses, None, None])
                continue
            signal, target = committed
            command = router[2 * (signal.bit ^ override) + target]
            advance(attempt, ACT)
            outcome = body.fire(signal, command)
            history.append([start, body.generation, None if outcome is not None else ACT,
                            pulses, signal.bit, command])
            if outcome is not None:
                return {"status": "fired", "outcome": outcome, "history": history}
    return {"status": "exhausted", "outcome": None, "history": history}

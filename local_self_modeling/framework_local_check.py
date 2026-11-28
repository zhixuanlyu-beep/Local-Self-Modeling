"""Guard commands using current physical effects, without epoch information."""

from collections import defaultdict
from functools import partial
from threading import Lock

from .framework import BodyEpisode, Memory
from .framework_drift import ACT, MAX_ATTEMPTS, SEAL
from .framework_noise import ACQUISITION_SIZE, FRAME_SIZE, SampleFrame, UnresolvedFrame


class PhysicalBody:
    def __init__(self, profile, body, actuator):
        self.profile = profile
        self.actuator = actuator
        self._body = BodyEpisode(profile, (*body, actuator, 0))
        self._configuration = body
        self._lock = Lock()
        self.fired = False

    def revise(self, body):
        with self._lock:
            self._replace(body)

    def _replace(self, body):
        if body == self._configuration:
            raise ValueError("revision must change the body")
        self._configuration = body
        self._body = BodyEpisode(self.profile, (*body, self.actuator, 0))

    def sample(self, socket, phase):
        with self._lock:
            return self._body._read_phase(socket, phase)


class LocalBody(PhysicalBody):
    def guarded_act(self, predicted_effect, command, fault):
        if max(fault.flip, fault.erase) >= FRAME_SIZE:
            raise ValueError("guard fault is outside its four-sample frame")
        with self._lock:
            if self.fired:
                raise ValueError("request already fired")
            frame = SampleFrame()
            for position in range(FRAME_SIZE):
                # Probes reveal the unmodified effect without committing a task action.
                observed = self._body._apply(self.actuator, 0)
                frame.receive(position, fault.deliver(position, observed))
            if frame.close() != predicted_effect:
                return None
            outcome = self._body._apply(self.actuator, command)
            self.fired = True
            return outcome


class Changes:
    def __init__(self, revisions):
        self.by_boundary = defaultdict(list)
        for event in revisions:
            self.by_boundary[event.attempt, event.boundary].append(event.body)
        self.count = 0

    def apply(self, body, attempt, boundary):
        for following in self.by_boundary[attempt, boundary]:
            body.revise(following)
            self.count += 1


def prepare(body, context, wiring, router, fault, advance, *, override):
    memory = Memory(wiring)
    frame = SampleFrame()
    for position in range(ACQUISITION_SIZE):
        advance(position)
        sample = body.sample(wiring.sensor, position // FRAME_SIZE)
        slot = position % FRAME_SIZE
        frame.receive(slot, fault.deliver(position, sample))
        if slot != FRAME_SIZE - 1:
            continue
        try:
            decoded = frame.close()
        except UnresolvedFrame:
            return {"samples": position + 1, "failure": "ambiguous_measurement"}
        memory.receive(decoded)
        memory.write(0)
        memory.write(1)
        frame = SampleFrame()
    advance(SEAL)
    signal = wiring.freeze(memory, context[2]).bit ^ override
    target = context[3]
    return {"samples": ACQUISITION_SIZE, "signal": signal,
            "predicted_effect": router[2 * signal], "command": router[2 * signal + target]}


def control(profile, context, wiring, router, revisions, fault, guard_fault, *, override=False):
    body = LocalBody(profile, context[:2], context[2])
    changes = Changes(revisions)

    history = []
    for attempt in range(MAX_ATTEMPTS):
        advance = partial(changes.apply, body, attempt)
        result = prepare(body, context, wiring, router, fault, advance, override=override)
        history.append(result)
        if "failure" in result:
            continue
        advance(ACT)
        outcome = body.guarded_act(result["predicted_effect"], result["command"], guard_fault)
        result["failure"] = "effect_changed" if outcome is None else None
        if outcome is not None:
            return {"status": "fired", "outcome": outcome, "history": history, "revisions": changes.count}
    return {"status": "exhausted", "outcome": None, "history": history, "revisions": changes.count}

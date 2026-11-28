"""Split physical confirmation into revocable probes and a short atomic commit."""

from functools import partial

from .framework import BITS
from .framework_drift import MAX_ATTEMPTS, SEAL
from .framework_local_check import Changes, PhysicalBody, prepare
from .framework_noise import FRAME_SIZE, SampleFrame


OPEN = SEAL + 1
FIRST_PROBE = OPEN + 1
CONFIRM = FIRST_PROBE + FRAME_SIZE
COMMIT = CONFIRM + 1


class PermitBody(PhysicalBody):
    def __init__(self, profile, body, actuator):
        super().__init__(profile, body, actuator)
        self._permit = None
        self._frame = None
        self._command = None

    def revise(self, body):
        with self._lock:
            changed = self._configuration[self.actuator] != body[self.actuator]
            self._replace(body)
            if changed:
                self._permit = None

    def open(self):
        with self._lock:
            if self.fired:
                raise ValueError("request already fired")
            self._permit = object()
            self._frame = SampleFrame()
            self._command = None
            return self._permit

    def probe(self, permit, position, fault):
        if max(fault.flip, fault.erase) >= FRAME_SIZE:
            raise ValueError("permit fault is outside its frame")
        with self._lock:
            if permit is None or permit is not self._permit:
                return False
            if self._command is not None:
                raise ValueError("permit already confirmed")
            effect = self._body._apply(self.actuator, 0)
            self._frame.receive(position, fault.deliver(position, effect))
            return True

    def confirm(self, permit, predicted, command):
        if predicted not in BITS or command not in BITS:
            raise ValueError("expected effect and command must be bits")
        with self._lock:
            if permit is None or permit is not self._permit:
                return "confirm_revoked"
            if self._command is not None:
                raise ValueError("permit already confirmed")
            if self._frame.close() != predicted:
                self._permit = None
                return "effect_mismatch"
            self._command = command
            return None

    def fire(self, permit):
        with self._lock:
            if permit is None or permit is not self._permit:
                return None
            if self._command is None:
                raise ValueError("permit must be confirmed before commit")
            result = self._body._apply(self.actuator, self._command)
            self.fired = True
            self._permit = None
            return result


def permit_steps(body, permit, step, fault, first_probe):
    step["probes"] = 0
    for position in range(FRAME_SIZE):
        yield first_probe + position
        if not body.probe(permit, position, fault):
            step["failure"] = "probe_revoked"
            return None
        step["probes"] += 1
    confirm = first_probe + FRAME_SIZE
    yield confirm
    step["failure"] = body.confirm(permit, step["predicted_effect"], step["command"])
    if step["failure"] is not None:
        return None
    yield confirm + 1
    outcome = body.fire(permit)
    step["failure"] = "commit_revoked" if outcome is None else None
    return outcome


def drive(steps, advance):
    while True:
        try:
            boundary = next(steps)
        except StopIteration as complete:
            return complete.value
        advance(boundary)


def execute_permit(body, permit, step, fault, advance, first_probe):
    return drive(permit_steps(body, permit, step, fault, first_probe), advance)


def control(profile, context, wiring, router, revisions, fault, probe_fault, *, override=False):
    body = PermitBody(profile, context[:2], context[2])
    changes = Changes(revisions)
    history = []
    for attempt in range(MAX_ATTEMPTS):
        advance = partial(changes.apply, body, attempt)
        step = prepare(body, context, wiring, router, fault, advance, override=override)
        history.append(step)
        if "failure" in step:
            continue
        advance(OPEN)
        outcome = execute_permit(body, body.open(), step, probe_fault, advance, FIRST_PROBE)
        if outcome is not None:
            return {"status": "fired", "outcome": outcome, "history": history, "revisions": changes.count}
    return {"status": "exhausted", "outcome": None, "history": history, "revisions": changes.count}

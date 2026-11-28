"""An actuator admits one queued operation at a time on its own schedule."""

from collections import deque
from dataclasses import dataclass
from itertools import count

from .framework import BITS
from .framework_local_progress import attempt_steps, validate_faults
from .framework_noise import Faults
from .framework_permit import PermitBody


@dataclass(frozen=True)
class Action:
    target: int
    acquisition_fault: Faults
    probe_fault: Faults


@dataclass(frozen=True)
class Receipt:
    ticket: int
    kind: str
    result: int | dict


class _LaneBody(PermitBody):
    def write(self, value):
        if value != self._configuration[self.actuator]:
            body = list(self._configuration)
            body[self.actuator] = value
            self.revise(tuple(body))

    def finish_request(self):
        with self._lock:
            self._permit = self._frame = self._command = None
            self.fired = False


class ActuatorQueue:
    """Own the selected bit; callers serialize arrivals and steps on this lane only."""

    def __init__(self, profile, actuator, effect, wiring, router):
        if any(type(value) is not int or value not in BITS for value in (actuator, effect)):
            raise ValueError("actuator and effect must be bits")
        self._router = tuple(router)
        if len(self._router) != 4 or any(type(value) is not int or value not in BITS for value in self._router):
            raise ValueError("router must supply four bit commands")
        self._body = _LaneBody(profile, (effect, 0) if actuator == 0 else (0, effect), actuator)
        self._wiring = wiring
        self._queue = deque()
        self._tickets = count()
        self._active = None

    @property
    def pending(self):
        return self._active is not None or bool(self._queue)

    def _enqueue(self, request):
        ticket = next(self._tickets)
        self._queue.append((ticket, request))
        return ticket

    def enqueue_write(self, effect):
        if type(effect) is not int or effect not in BITS:
            raise ValueError("effect must be a bit")
        return self._enqueue(effect)

    def enqueue_action(self, target, acquisition_fault=Faults(), probe_fault=Faults()):
        if type(target) is not int or target not in BITS:
            raise ValueError("target must be a bit")
        validate_faults(acquisition_fault, probe_fault)
        return self._enqueue(Action(target, acquisition_fault, probe_fault))

    def _action_steps(self, action):
        try:
            return (yield from attempt_steps(self._body, self._wiring, self._router, action.target,
                                             action.acquisition_fault, action.probe_fault))
        finally:
            self._body.finish_request()

    def step(self):
        """Execute one admitted operation and return a receipt on job completion."""
        if not self.pending:
            return None
        if self._active is None:
            ticket, job = self._queue.popleft()
            if not isinstance(job, Action):
                self._body.write(job)
                return Receipt(ticket, "write", job)
            operations = self._action_steps(job)
            next(operations)  # Position at the opening operation.
        else:
            ticket, operations = self._active
            self._active = None

        try:
            next(operations)
        except StopIteration as complete:
            return Receipt(ticket, "action", complete.value)
        self._active = (ticket, operations)
        return None

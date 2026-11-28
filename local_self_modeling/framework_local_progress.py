"""Use a query-local observation and a resumable sequence of permit attempts."""

from functools import partial
from itertools import count

from .framework import BITS, Memory
from .framework_noise import FRAME_SIZE, SampleFrame, UnresolvedFrame
from .framework_permit import drive, permit_steps


OPEN = 0
FIRST_SAMPLE = OPEN + 1
SEAL = FIRST_SAMPLE + FRAME_SIZE
FIRST_PROBE = SEAL + 1
CONFIRM = FIRST_PROBE + FRAME_SIZE
COMMIT = CONFIRM + 1


def projected_signal(wiring, actuator, observed):
    memory = Memory(wiring)
    for phase in BITS:
        memory.receive(observed if phase == actuator else 0)
        memory.write(0)
        memory.write(1)
    return wiring.freeze(memory, actuator).bit


def validate_faults(acquisition_fault, probe_fault):
    if max(acquisition_fault.flip, acquisition_fault.erase,
           probe_fault.flip, probe_fault.erase) >= FRAME_SIZE:
        raise ValueError("local fault is outside its four-sample frame")


def attempt_steps(body, wiring, router, target, acquisition_fault, probe_fault):
    validate_faults(acquisition_fault, probe_fault)
    yield OPEN
    permit = body.open()
    frame = SampleFrame()
    for position in range(FRAME_SIZE):
        yield FIRST_SAMPLE + position
        raw = body.sample(wiring.sensor, body.actuator)
        frame.receive(position, acquisition_fault.deliver(position, raw))
    try:
        observed = frame.close()
    except UnresolvedFrame:
        return {"failure": "ambiguous_measurement", "outcome": None}
    yield SEAL
    signal = projected_signal(wiring, body.actuator, observed)
    step = {"signal": signal, "predicted_effect": router[2 * signal], "command": router[2 * signal + target]}
    step["outcome"] = yield from permit_steps(body, permit, step, probe_fault, FIRST_PROBE)
    return step


def attempt(body, wiring, router, target, acquisition_fault, probe_fault, advance):
    return drive(attempt_steps(body, wiring, router, target, acquisition_fault, probe_fault), advance)


def attempts(body, wiring, router, target, advance, faults):
    """Yield one result per admitted attempt with no request-wide retry budget."""
    for index in count():
        acquisition_fault, probe_fault = faults(index)
        result = attempt(body, wiring, router, target, acquisition_fault, probe_fault, partial(advance, index))
        yield result
        if result["outcome"] is not None:
            return

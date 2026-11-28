"""Generate calibration coverage from a physical state thread and a relative intervention."""

from . import framework_native_admission as admission
from . import framework_native_control as control
from . import framework_native_formation as training
from .framework import BITS
from .framework_native import packet
from .framework_native_noise import select_two


DIAGNOSTIC = "CALIBRATION.DIAGNOSTIC"


def append_trial(net, macros, lane, ticket, index, profile, invert, *, command_works):
    record = training.encode_episode(net, macros, index)
    held, measured = training.replicate(net, macros, ("F", admission.tail(lane)), 2)
    training.attach_trial_from(net, macros, index, profile, invert, measured, command_works=command_works)
    arity = len(training.RECORDS)
    sealed, evidence = training.replicate(net, macros, record, 2, arity)
    rows = [[control.pair(net, macros, packet(net, macros, effect), packet(net, macros, code, arity))
             for code in range(arity)] for effect in BITS]
    bundle = select_two(net, macros, held, sealed, rows)
    admission.release(net, macros, lane, ticket, bundle)
    return evidence


def append_intervention(net, macros, lane, ticket, *, changes=True):
    """Request a relative change to the selected actuator's state."""
    next_effects = (1, 0) if changes else (0, 1)
    admission.append(net, macros, lane, ticket, [(effect, (effect,)) for effect in next_effects])


def attach_exploration(net, macros, lane, profile, invert, *, changes=True, command_works=True):
    """Observe, request a body change, and observe again without a second seed."""
    first = append_trial(net, macros, lane, 0, 0, profile, invert, command_works=command_works)
    append_intervention(net, macros, lane, 1, changes=changes)
    second = append_trial(net, macros, lane, 2, 1, profile, invert, command_works=command_works)
    training.join_records(net, macros, first, second, diagnostic=DIAGNOSTIC)

"""Route the native state, learned policy, and diagnostic through guarded repairs."""

from dataclasses import dataclass

from . import framework_native_admission as admission
from . import framework_native_control as control
from . import framework_native_exploration as exploration
from . import framework_native_formation as training
from .framework import BITS
from .framework_native import bit_menu, choose, packet
from .framework_native_noise import select_two


POLICY = "RECOVERY.POLICY"
DIAGNOSTIC = "RECOVERY.DIAGNOSTIC"
ALTERNATE_USED = "RECOVERY.ALTERNATE_USED"
FEEDBACK_USED = "RECOVERY.FEEDBACK_USED"
SENSOR_MODE = "RECOVERY.SENSOR_MODE"
ROUNDS = "primary", "alternate", "feedback"


@dataclass(frozen=True)
class Resources:
    primary_changes: bool
    alternate_changes: bool
    primary_readable: bool
    feedback_readable: bool
    command_works: bool = True


@dataclass(frozen=True)
class Calibration:
    body: tuple
    policy: tuple
    diagnostic: tuple


def branch(net, macros, predicate, prior, replacement):
    return choose(net, macros, predicate, control.pair(net, macros, prior, replacement))


def relative_change(net, macros, lane, chooser, resources):
    rows = []
    for effect in BITS:
        values = (effect ^ resources.primary_changes, effect ^ resources.alternate_changes)
        rows.append([control.pair(net, macros, packet(net, macros, value), packet(net, macros, value)) for value in values])
    result = select_two(net, macros, ("F", admission.tail(lane)), chooser, rows)
    admission.release(net, macros, lane, 1, result)


def calibrate(net, macros, state, lane, chooser, profile, invert, resources):
    control.expose(net, macros, state, admission.tail(lane))
    first = exploration.append_trial(net, macros, lane, 0, 0, profile, invert, command_works=resources.command_works)
    relative_change(net, macros, lane, chooser, resources)
    second = exploration.append_trial(net, macros, lane, 2, 1, profile, invert, command_works=resources.command_works)
    diagnostic = f"{lane}.record"
    training.join_records(net, macros, first, second, diagnostic=diagnostic, prefix=f"{lane}.")
    code, audit = training.replicate(net, macros, ("F", diagnostic), 2, len(training.DISPOSITIONS))
    control.expose(net, macros, audit, f"{lane}.diagnostic")
    return Calibration(("F", admission.tail(lane)), ("F", f"{lane}.{training.POLICY}"), code)


def repair(net, macros, current, trigger, lane, changer, profile, invert, resources):
    test, old_code = training.replicate(net, macros, current.diagnostic, 2, len(training.DISPOSITIONS))
    predicate = choose(net, macros, test, bit_menu(net, macros, [int(status == trigger) for status in training.DISPOSITIONS]))
    admit, state_switch, policy_switch, code_switch, ran = training.replicate(net, macros, predicate, 5)
    prior_state, pending = training.replicate(net, macros, current.body, 2)
    incoming = branch(net, macros, admit, (net.cell("e"), 0), pending)
    result = calibrate(net, macros, incoming, lane, changer, profile, invert, resources)
    return Calibration(
        branch(net, macros, state_switch, prior_state, result.body),
        branch(net, macros, policy_switch, current.policy, result.policy),
        branch(net, macros, code_switch, old_code, result.diagnostic),
    ), ran


def attach_recovery(net, macros, initial, invert, resources, *, lane="a"):
    """Start once. Only the two native diagnostic predicates can admit repairs."""
    primary_profile = "standard" if resources.primary_readable else "masked"
    feedback_profile = "repaired" if resources.feedback_readable else "masked"
    primary = calibrate(net, macros, packet(net, macros, initial), ROUNDS[0], packet(net, macros, 0),
                        primary_profile, invert, resources)
    current, alternate_used = repair(net, macros, primary, "missing_tag", ROUNDS[1], packet(net, macros, 1),
                                     primary_profile, invert, resources)
    selected_changer, alternate_audit = training.replicate(net, macros, alternate_used, 2)
    final, feedback_used = repair(net, macros, current, "conflicting_tag", ROUNDS[2], selected_changer,
                                  feedback_profile, invert, resources)
    if resources.feedback_readable:
        sensor, feedback_audit = training.replicate(net, macros, feedback_used, 2)
    else:
        sensor, feedback_audit = packet(net, macros, 0), feedback_used
    values = (final.body, final.policy, final.diagnostic, alternate_audit, feedback_audit, sensor)
    labels = (admission.tail(lane), POLICY, DIAGNOSTIC, ALTERNATE_USED, FEEDBACK_USED, SENSOR_MODE)
    for value, label in zip(values, labels):
        control.expose(net, macros, value, label)

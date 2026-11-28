"""Thread a physical effect through one native noisy action and its queue handoff."""

from . import framework_native_admission as admission
from . import framework_native_control as control
from . import framework_native_noise as frame
from .framework import BITS
from .framework_native import choose, packet
from .framework_noise import FRAME_SIZE


def prefix(lane, ticket):
    return f"{lane}.action.{ticket}."


def pack(net, macros, ports):
    iterator = iter(ports)
    packed = next(iterator)
    for port in iterator:
        packed = control.pair(net, macros, packed, port)
    return packed


def unpack(net, macros, packed, size):
    right_to_left = []
    for _ in range(size - 1):
        packed, right = control.split(net, macros, packed)
        right_to_left.append(right)
    return (packed, *reversed(right_to_left))


def emit_frame(net, macros, incoming, sensor_invert, faults):
    """Only the native input packet chooses which of the two physical words to emit."""
    frames = []
    for effect in BITS:
        raw = effect ^ sensor_invert
        frames.append(pack(net, macros, (
            packet(net, macros, frame.SYMBOLS.index(faults.deliver(position, raw)), len(frame.SYMBOLS))
            for position in range(FRAME_SIZE)
        )))
    chosen = choose(net, macros, incoming, macros.build_menu(net, frames).principal)
    return unpack(net, macros, chosen, FRAME_SIZE)


def measure(net, macros, incoming, name, sensor_invert, faults):
    frame.attach_decoder(net, macros, name)
    samples = emit_frame(net, macros, incoming, sensor_invert, faults)
    for position, sample in enumerate(samples):
        macros.macro_connect(net, sample, ("F", frame.slot(name, position)))
    return "F", frame.outputs(name)[2]


def response(net, macros, effect, authorized, command):
    outcome = packet(net, macros, effect ^ command) if authorized else (net.cell("e"), 0)
    receipt = pack(net, macros, (packet(net, macros, authorized), packet(net, macros, command), outcome))
    return control.pair(net, macros, packet(net, macros, effect), receipt)


def guarded_response(net, macros, physical, current, predicted, command):
    checks = [[packet(net, macros, int(effect == forecast)) for forecast in BITS] for effect in BITS]
    authorized = frame.select_two(net, macros, current, predicted, checks)
    actions = []
    for effect in BITS:
        rows = [macros.build_menu(net, [response(net, macros, effect, ok, route) for route in BITS]).principal
                for ok in BITS]
        actions.append(rows)
    ready = frame.select_two(net, macros, physical, authorized, actions)
    return choose(net, macros, command, ready)


def append_action(net, macros, lane, ticket, profile, invert, router, acquisition, verification, *,
                  override=False, policy=None, sensor_mode=None):
    """Compile a request without knowing the lane state or the late target."""
    if profile not in ("standard", "repaired"):
        raise ValueError("unknown native queue sensor profile")
    if (router is None) == (policy is None):
        raise ValueError("provide either a router table or a learned policy port")
    name = prefix(lane, ticket)
    forks = [pack(net, macros, (packet(net, macros, effect) for _ in range(3))) for effect in BITS]
    chosen = choose(net, macros, ("F", admission.tail(lane)), macros.build_menu(net, forks).principal)
    physical, sensor, check = unpack(net, macros, chosen, 3)
    if sensor_mode is not None:
        polarities = [[packet(net, macros, effect ^ mode) for mode in BITS] for effect in BITS]
        sensor = frame.select_two(net, macros, sensor, sensor_mode, polarities)
    pulse = measure(net, macros, sensor, name + "acq", int(profile == "repaired"), acquisition)
    control.freeze_pulse(net, macros, pulse, invert, prefix=name)
    if policy is None:
        control.prepare_readout(net, macros, router, override=override, prefix=name)
    else:
        control.prepare_policy_readout(net, macros, policy, override=override, prefix=name)
    current = measure(net, macros, check, name + "guard", 0, verification)
    bundle = guarded_response(net, macros, physical, current, ("F", name + control.PREDICTED),
                              ("F", name + control.COMMAND))
    admission.release(net, macros, lane, ticket, bundle)


def supply_goal(net, macros, lane, ticket, goal):
    label = prefix(lane, ticket) + control.GOAL
    if ("F", label) not in net.free:
        raise ValueError("native action goal port is not open")
    control.supply(net, macros, label, goal)

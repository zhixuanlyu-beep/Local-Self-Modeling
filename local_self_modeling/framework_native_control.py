"""Build literal native sensing, readout, and physical check stages."""

from .framework import BITS
from .framework_native import bit_menu, choose, packet


MODEL = "MODEL"
DISPATCH = "DISPATCH"
GOAL = "GOAL"
PREDICTED = "PREDICTED"
COMMAND = "COMMAND"
STATUS = "STATUS"
OUTCOME = "OUTCOME"
CURRENT = "CURRENT"


def pair(net, macros, first, second):
    root = net.cell("g")
    macros.macro_connect(net, first, (root, 1))
    macros.macro_connect(net, second, (root, 2))
    return root, 0


def split(net, macros, packed):
    root = net.cell("g")
    macros.macro_connect(net, packed, (root, 0))
    return (root, 2), (root, 1)


def expose(net, macros, value, label):
    macros.macro_connect(net, value, net.boundary(label))


def supply(net, macros, label, bit):
    macros.macro_connect(net, ("F", label), packet(net, macros, bit))


def acquire(Net, macros, profile, actuator_effect, invert):
    senses = {"standard": (0, 1), "repaired": (1, 0), "masked": (0, 0)}
    net = Net()
    pulse = choose(net, macros, packet(net, macros, actuator_effect), bit_menu(net, macros, senses[profile]))
    freeze_pulse(net, macros, pulse, invert)
    return net


def freeze_pulse(net, macros, pulse, invert, *, prefix=""):
    copies = macros.build_menu(net, [
        pair(net, macros, packet(net, macros, bit ^ invert), packet(net, macros, bit ^ invert)) for bit in BITS
    ])
    model, dispatch = split(net, macros, choose(net, macros, pulse, copies.principal))
    expose(net, macros, model, prefix + MODEL)
    expose(net, macros, dispatch, prefix + DISPATCH)


def readout_signal(net, macros, override, prefix):
    signal = ("F", prefix + DISPATCH)
    if override:
        signal = choose(net, macros, signal, bit_menu(net, macros, (1, 0)))
    return signal


def policy_menu(net, macros, router):
    return macros.build_menu(net, [
        pair(net, macros, packet(net, macros, router[i]), bit_menu(net, macros, router[i:i + 2]))
        for i in (0, 2)
    ]).principal


def route(net, macros, signal, menu, prefix):
    predicted, row = split(net, macros, choose(net, macros, signal, menu))
    expose(net, macros, predicted, prefix + PREDICTED)
    expose(net, macros, choose(net, macros, net.boundary(prefix + GOAL), row), prefix + COMMAND)


def prepare_readout(net, macros, router, *, override=False, prefix=""):
    signal = readout_signal(net, macros, override, prefix)
    route(net, macros, signal, policy_menu(net, macros, router), prefix)


def prepare_policy_readout(net, macros, policy, *, override=False, prefix=""):
    signal = readout_signal(net, macros, override, prefix)
    route(net, macros, signal, policy, prefix)


def prepare_guard(net, macros):
    """Use the independent current effect to choose a physical response row."""
    effect_rows = []
    for effect in BITS:
        predictions = []
        for predicted in BITS:
            ok = effect == predicted
            outcomes = [packet(net, macros, effect ^ command) if ok else (net.cell("e"), 0) for command in BITS]
            outcome_menu = macros.build_menu(net, outcomes).principal
            predictions.append(pair(net, macros, packet(net, macros, int(ok)), outcome_menu))
        effect_rows.append(macros.build_menu(net, predictions).principal)
    selected_effect = choose(net, macros, net.boundary(CURRENT), macros.build_menu(net, effect_rows).principal)
    selected_prediction = choose(net, macros, ("F", PREDICTED), selected_effect)
    status, response = split(net, macros, selected_prediction)
    expose(net, macros, status, STATUS)
    expose(net, macros, choose(net, macros, ("F", COMMAND), response), OUTCOME)


def prepare_bypass(net, macros):
    macros.macro_connect(net, ("F", PREDICTED), (net.cell("e"), 0))
    options = macros.build_menu(net, [bit_menu(net, macros, (effect, 1 - effect)) for effect in BITS])
    response = choose(net, macros, net.boundary(CURRENT), options.principal)
    expose(net, macros, choose(net, macros, ("F", COMMAND), response), OUTCOME)

"""Learn a joint affine action from four receipts in the pinned native IC."""

from hashlib import sha256
from pathlib import Path

from .evidence import check_replay
from .framework_native import choose, packet
from .framework_native_control import expose, supply
from .framework_native_formation import replicate
from .framework_native_noise_study import normalize
from .native_admission_explore import clone
from .native_bounded import erase
from .native_free_transfer import read_pair
from .native_goal_relation import AND, BITS, XOR, gate, tap, unary
from .native_validation import modules
from .validation import read_json

PLAN = Path(__file__).resolve().parents[1] / "experiments/native-transfer-cost.json"
BASIS = (0, 1, 2, 4)
TEST = (3, 5, 6, 7)
MODES = ("reuse", "bypass", "flip_coordinate", "flip_weight")
LANES = range(3)
OLD = tuple(f"old.{a}.{i}" for a in range(8) for i in LANES)
MODEL = ("bias", "w0", "w1", "w2")
INPUT = ("x0", "x1", "x2")


def fixture(rule, x):
    if rule == 16:
        return int((x & 3) == 3)
    return (rule >> 3) ^ ((rule & x).bit_count() % 2)


def probe(net, macros, effect, name):
    """Only the simulator's physical menu sees the required effect."""
    command = packet(net, macros, 0)
    success = unary(net, macros, command, (1 - effect, effect))
    return unary(net, macros, tap(net, macros, success, name), (1, 0))


def finish(Net, macros, net, labels, receipts, reverse):
    normalize(net, last=reverse)
    values = read_pair(Net, net, labels + receipts)
    for label in receipts:
        erase(net, macros, label)
    normalize(net, last=reverse)
    check_replay(read_pair(Net, net, labels), values[:len(labels)], "audit erasure")
    return values[len(labels):], values[:len(labels)]


def pretrain(Net, macros, physical, reverse):
    net = Net()
    receipts = tuple("ok." + name for name in OLD)
    for k, name in enumerate(OLD):
        address, lane = divmod(k, 3)
        effect = (physical[address] >> lane) & 1
        expose(net, macros, probe(net, macros, effect, receipts[k]), name)
    return net, finish(Net, macros, net, OLD, receipts, reverse)


def calibrate(Net, macros, net, effects, reverse):
    receipts = tuple(f"success.{a}" for a in BASIS)
    observed = [probe(net, macros, value, name) for value, name in zip(effects, receipts)]
    copies = replicate(net, macros, observed[0], 4)
    expose(net, macros, copies[0], "bias")
    for name, zero, single in zip(MODEL[1:], copies[1:], observed[1:]):
        expose(net, macros, gate(net, macros, zero, single, XOR), name)
    success, values = finish(Net, macros, net, OLD + MODEL, receipts, reverse)
    return [success, values[len(OLD):]]


def lookup(Net, macros, net, address, reverse):
    # One packet selects a row of the previously learned table, not a physical bit.
    keys = replicate(net, macros, packet(net, macros, address, 8), 3, arity=8)
    for i, key in enumerate(keys):
        slots = [net.boundary("slot." + name) for name in OLD[i::3]]
        menu = macros.build_menu(net, slots)
        for slot, name in zip(slots, OLD[i::3]):
            macros.macro_connect(net, slot, ("F", name))
        expose(net, macros, choose(net, macros, key, menu.principal), INPUT[i])
    normalize(net, last=reverse)
    return read_pair(Net, net, MODEL + INPUT)[4:]


def predict(Net, macros, net, address, mode, reverse):
    total = ("F", "bias")
    for i in LANES:
        bit, weight = ("F", INPUT[i]), ("F", MODEL[i + 1])
        if mode == "bypass":
            erase(net, macros, INPUT[i])
            bit = packet(net, macros, address >> i & 1)
        if mode == "flip_coordinate" and i == 2:
            bit = unary(net, macros, bit, (1, 0))
        if mode == "flip_weight" and i == 2:
            weight = unary(net, macros, weight, (1, 0))
        total = gate(net, macros, total, gate(net, macros, bit, weight, AND), XOR)
    expose(net, macros, total, "prediction")
    normalize(net, last=reverse)
    return read_pair(Net, net, ("prediction",))[0]


def deploy(Net, macros, net, effect, goal, reverse):
    action = gate(net, macros, ("F", "prediction"), net.boundary("goal"), XOR)
    command = tap(net, macros, action, "command")
    expose(net, macros, unary(net, macros, command, (effect, 1 - effect)), "output")
    supply(net, macros, "goal", goal)
    normalize(net, last=reverse)
    return read_pair(Net, net, ("command", "output"))


def execute(Net, macros, swapped, reverse):
    physical = [a ^ 4 if swapped and (a & 3) == 3 else a for a in range(8)]
    old, (receipts, decoder) = pretrain(Net, macros, physical, reverse)
    runs = []
    for rule in range(17):
        frozen = clone(old)
        training = calibrate(Net, macros, frozen, [fixture(rule, physical[a]) for a in BASIS], reverse)
        rows = []
        for address in TEST:
            selected = clone(frozen)
            coordinates = lookup(Net, macros, selected, address, reverse)
            branches = {}
            for mode in MODES:
                cut = clone(selected)
                prediction = predict(Net, macros, cut, address, mode, reverse)
                outcomes = [deploy(Net, macros, clone(cut), fixture(rule, physical[address]), goal, reverse)
                            for goal in BITS]
                branches[mode] = [prediction, outcomes]
            rows.append([address, coordinates, branches])
        runs.append({"rule": rule, "training": training, "rows": rows})
    return {"swapped": swapped, "old": [receipts, decoder], "runs": runs}


def metadata():
    raw = PLAN.read_bytes()
    return {"plan": read_json(raw), "sha256": sha256(raw).hexdigest()}


def evidence(upstream, *, reverse=False):
    report = metadata()
    primitive, _, _, macros = modules(upstream, report["plan"]["revision"],
                                      extra=("lafont_ic_macro_builder",))
    report["cases"] = [execute(primitive.Net, macros, swap, reverse) for swap in (False, True)]
    audit(report)
    return report


def audit(report):
    from .transfer_cost_reference import native_cases

    check_replay(report, {**metadata(), "cases": native_cases()}, "native transfer cost")


def verify(report, upstream):
    audit(report)
    check_replay(report, evidence(upstream, reverse=True), "reverse native replay")
    return sum(len(case["runs"]) for case in report["cases"])

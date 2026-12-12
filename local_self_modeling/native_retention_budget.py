"""A single copied IC program carries mutable rules, gate and spent units."""

from functools import partial

from .evidence import check_replay
from .joint_emergence import protocol
from .native_joint_emergence import STATE, move
from .native_rule_formation import LATE, construct, expected
from .native_rule_reuse import Recipe, execute
from .native_validation import modules

STUDY = "native-retention-budget"
GATE = ("retain.success", "retain.failure", "retain.timeout")
SPENT = tuple(f"spent.{i}" for i in range(4))
MEMORY = (*STATE, *GATE, *SPENT)


def retain(net, macros, c, outputs, released, success):
    keep = c.mux(released, GATE[2], c.mux(success, GATE[1], GATE[0]))
    charge = c.invert(success)
    depleted = charge
    for digit in SPENT:
        depleted = c.both(depleted, digit)
    mutate = c.either(depleted, c.invert(keep))
    outputs.update(depleted=depleted, mutate=mutate)
    new = tuple("new." + name for name in MEMORY)
    for i, old in enumerate((*STATE, *GATE)):
        outputs[new[i]] = c.xor(old, c.both(mutate, f"noise{i}"))
    for label, digit in zip(new[-4:], c.add(SPENT, charge)):
        outputs[label] = c.mux(mutate, digit, 0)
    c.lower(net, macros, outputs)
    move(net, macros, new, MEMORY)


def transition(word, task, noise, drift):
    spent, active = divmod(word, 2**21)
    gate, program = divmod(active, 2**18)
    early, late, _ = expected(program, task, noise)
    if early[-1]:
        late[1] ^= drift[0]
    kind = 2 if not early[-1] else 1 - late[1]
    remaining = 16 - spent - int(kind != 0)
    mutate = not remaining or not gate & (1 << kind)
    late.extend([int(not remaining), int(mutate)])
    following = active ^ (1 << noise) if mutate else active + (16 - remaining) * 2**21
    return early, late, following


RECIPE = Recipe(MEMORY, (*LATE, "depleted", "mutate"), 21,
                partial(construct, retention=retain), transition, ("inversion",))


def evidence(upstream):
    report = protocol(STUDY)
    primitive, _, _, macros, fast = modules(upstream, report["plan"]["revision"],
                                            extra=("lafont_ic_macro_builder", "ic_fast_reducer"))
    report["runs"] = []
    for seed, start, drift in ((0, 0, [0] * 48), (1, 7 << 18, [0] * 17),
                               (2, (7 << 18) + 150833, [0] * 16 + [1] * 17)):
        orders = {order: execute(fast.FastNet, primitive.Net, macros, order, seed, len(drift),
                                 recipe=RECIPE, start=start, inversion=drift) for order in ("fifo", "lifo")}
        report["runs"].append(dict(seed=seed, start=start, drift=drift, orders=orders))
    return report


def verify(report, upstream):
    check_replay(report, evidence(upstream), STUDY)
    return sum(len(run["drift"]) for run in report["runs"])

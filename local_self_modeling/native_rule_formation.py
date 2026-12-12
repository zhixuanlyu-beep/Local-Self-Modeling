"""Native acquisition of variable probe, encoding, release and action tables."""

from random import Random

from .evidence import check_replay
from .framework_native import packet
from .framework_native_control import expose, supply
from .framework_native_exploration_study import add_reference_ordinal
from .framework_native_noise_study import assert_terminal
from .joint_emergence import protocol
from .native_bounded import erase
from .native_joint_emergence import Circuit, STATE, move, observed, read_word, reduce
from .native_validation import modules
from .receipt_retention import TASKS, receipt
from .rule_formation_reference import evaluate, tables

STUDY = "native-rule-formation"
EARLY = ("i0", "a0", "s0", "r0", "i1", "a1", "s1", "r1", "slot0", "slot1", "released")
LATE = ("route", "success")
NEW = tuple("new." + key for key in STATE)


def screen():
    result = []
    for seed in range(256):
        rng = Random(seed)
        word = last = 0
        for step in range(1024):
            noise = rng.randrange(18)
            if not receipt(word, TASKS[step % 16]):
                word ^= 1 << noise
                last = step + 1
        stable = all(receipt(word, task) for task in TASKS)
        result.append([seed, word, last if stable else None])
    return result


def construct(net, macros, *, retention=None):
    c = Circuit()
    slots = [0, 0]
    socket = ok = released = 0
    taps = []
    for _ in range(2):
        active = c.invert(released)
        socket = c.lookup(STATE[:4], (ok, socket))
        action = c.lookup(STATE[4:6], (ok,))
        effect = c.mux(socket, "body0", "body1")
        ok = c.invert(c.xor(action, effect))
        write = c.lookup(STATE[6:10], (ok, action))
        publish = c.lookup(STATE[10:14], (ok, socket))
        taps.extend(c.both(active, value) for value in (socket, action, ok, publish))
        for k in range(2):
            enabled = c.both(active, socket if k else c.invert(socket))
            slots[k] = c.mux(enabled, slots[k], write)
        released = c.either(released, publish)
    selected = c.mux("actuator", *slots)
    route = c.lookup(STATE[14:], ("goal", selected))
    physical = c.mux("actuator", "body0", "body1")
    if retention is not None:
        physical = c.xor(physical, "inversion")
    success = c.both(released, c.invert(c.xor(c.xor(route, physical), "goal")))
    outputs = dict(zip(EARLY, (*taps, *slots, released)))
    outputs.update(route=c.both(released, route), success=success)
    if retention is not None:
        retention(net, macros, c, outputs, released, success)
    else:
        failed = c.invert(success)
        for i, (old, new) in enumerate(zip(STATE, NEW)):
            outputs[new] = c.xor(old, c.both(failed, f"noise{i}"))
        c.lower(net, macros, outputs)
        move(net, macros, NEW, STATE)


def expected(word, task, noise):
    a, b, j, g = task
    program = tables(word)
    trace = []
    evaluate(program, 2 * a + b, trace)
    early = []
    slots = [0, 0]
    previous = 0
    for _ in range(2):
        index = program[0][previous]
        bit = program[1][previous % 2]
        outcome = int(bit == task[index])
        previous = index * 2 + outcome
        slots[index] = program[2][bit * 2 + outcome]
        publish = program[3][previous]
        early.extend([index, bit, outcome, publish])
        if publish:
            break
    early += [0] * (8 - len(early)) + slots + [int(bool(trace))]
    late = [trace[2 * j + g][k] for k in ("route", "success")] if trace else [0, 0]
    return early, late, word if late[1] else word ^ (1 << noise)


def execute(Net, primitive, macros, order, seed, length):
    net = Net()
    for name in STATE:
        expose(net, macros, packet(net, macros, 0), name)
    rng = Random(seed)
    inputs = [rng.randrange(18) for _ in range(length)]
    word = 0
    rows = []
    for step, noise in enumerate(inputs):
        task = TASKS[step % 16]
        construct(net, macros)
        for i in range(2):
            supply(net, macros, f"body{i}", task[i])
        for i in range(18):
            supply(net, macros, f"noise{i}", int(noise == i))
        first, peak = reduce(net, order)
        early = [observed(net, key) for key in EARLY]
        for label, value in zip(("actuator", "goal"), task[2:]):
            supply(net, macros, label, value)
        second, _ = reduce(net, order)
        late = [observed(net, key) for key in LATE]
        for name in (*EARLY, *LATE):
            erase(net, macros, name)
        third, _ = reduce(net, order)
        actual = read_word(net, STATE)
        before, after, word = expected(word, task, noise)
        check_replay([early, late, actual], [before, after, word], f"native rule trial {step}")
        target = primitive()
        for i, name in enumerate(STATE):
            add_reference_ordinal(target, name, word >> i & 1, 2)
        assert_terminal(net, target)
        rows.append([noise, early, late, actual, first + second + third, peak, len(net.nodes)])
    return rows


def evidence(upstream):
    report = protocol(STUDY)
    primitive, _, _, macros, fast = modules(upstream, report["plan"]["revision"],
                                            extra=("lafont_ic_macro_builder", "ic_fast_reducer"))
    report["screen"] = screen()
    successful = [(entry, seed) for seed, _, entry in report["screen"] if entry is not None]
    censored = [seed for seed, _, entry in report["screen"] if entry is None]
    runs = []
    if successful:
        entry, seed = min(successful)
        runs.append((seed, entry + 32))
    else:
        runs.append((0, 1024))
    if censored:
        runs.append((min(censored), 32))
    report["runs"] = [dict(seed=seed, orders={
        order: execute(fast.FastNet, primitive.Net, macros, order, seed, length)
        for order in ("fifo", "lifo")}) for seed, length in runs]
    return report


def verify(report, upstream):
    # Recompute the selection process independently from all four truth-table
    # rows per body, including the failed seeds that were not executed on IC.
    trials = []
    for seed in range(256):
        rng = Random(seed)
        state = 0
        last = 0
        for t in range(1024):
            bit = rng.randrange(18)
            trace = []
            evaluate(tables(state), (t // 4) % 4, trace)
            if not trace or not trace[t % 4]["success"]:
                state ^= 2**bit
                last = t + 1
        passed = sum(evaluate(tables(state), body) for body in range(4))
        trials.append([seed, state, last if passed == 16 else None])
    check_replay(report["screen"], trials, "independent IC demonstration screen")
    check_replay(report, evidence(upstream), STUDY)
    return sum(len(row["orders"]["fifo"]) for row in report["runs"])

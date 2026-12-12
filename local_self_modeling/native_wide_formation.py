"""Original joint controller with an internal finite pseudorandom edit source."""

from .evidence import check_replay
from .formation_barriers import source_archive
from .framework_native import packet
from .framework_native_control import expose
from .framework_native_exploration_study import add_reference_ordinal
from .framework_native_noise_study import assert_terminal
from .joint_emergence import EDITS, protocol
from .native_autonomous_choice import STARTED, physical_reference
from .native_joint_emergence import (
    CANDIDATE, COUNT, STATE, SURVEY, VALUE, Circuit, make_net, move, read_word, run_block,
)
from .native_joint_emergence_reference import terminal
from .native_validation import modules

STUDY = "native-wide-formation"
REGISTER = tuple(f"lfsr.{i}" for i in range(16))


def advance(x):
    for _ in range(5):
        x = (x >> 1) ^ (0xb400 if x & 1 else 0)
    return x


def screen(winners):
    following = [advance(i) for i in range(65536)]
    changes = [EDITS[i % 21] for i in range(32)]
    rows = []
    for seed in range(1, 65536):
        state, reg = 0, following[seed]
        first = recovery = None
        for step in range(1, 257):
            state ^= changes[reg & 31]
            reg = following[reg]
            if state in winners:
                first = step
                break
        if first:
            reg = following[following[reg]]
            for step in range(1, 257):
                state ^= changes[reg & 31]
                reg = following[reg]
                if state ^ 15 in winners:
                    recovery = step
                    break
        rows.append([first, recovery])
    return rows


def begin(net, macros, proposal):
    circuit = Circuit()
    enabled = circuit.both(STARTED, circuit.invert(VALUE[-1]))
    outputs = {}
    for bit, (name, candidate) in enumerate(zip(STATE, CANDIDATE)):
        menu = [(EDITS[i % 21] >> bit) & 1 for i in range(32)]
        toggle = circuit.both(enabled, circuit.lookup(menu, REGISTER[:5]))
        outputs[candidate] = circuit.xor(name, toggle)
    register = REGISTER
    for _ in range(5):
        shifted = (*register[1:], 0)
        register = tuple(circuit.xor(register[0], v) if i in (10, 12, 13, 15) else v
                         for i, v in enumerate(shifted))
    outputs.update(zip(COUNT, [0] * 5))
    outputs[SURVEY] = circuit.invert(enabled)
    retained = (*STATE, VALUE[-1], *REGISTER, STARTED)
    fresh = tuple("keep." + name for name in retained)
    outputs.update(zip(fresh, (*STATE, VALUE[-1], *register, 1)))
    circuit.lower(net, macros, outputs)
    move(net, macros, fresh, retained)


def schedules(rows):
    successes = [(first + second, seed) for seed, (first, second) in enumerate(rows, 1) if second]
    hits = [(first, seed) for seed, (first, _) in enumerate(rows, 1) if first]
    if successes:
        _, seed = min(successes)
        first, second = rows[seed - 1]
        yield seed, [0] * (first + 2) + [1] * (second + 3)
    elif hits:
        first, seed = min(hits)
        yield seed, [0] * (first + 2) + [1] * 16
    else:
        yield 1, [0] * 32
    failure = next((seed for seed, (first, _) in enumerate(rows, 1) if not first), None)
    if failure:
        yield failure, [0] * 12


def execute(primitive, Net, macros, order, seed, schedule):
    net = make_net(Net, macros, 0)
    for i, name in enumerate((*REGISTER, STARTED)):
        expose(net, macros, packet(net, macros, seed >> i & 1), name)
    reg = seed
    site = score = 0
    rows = []
    for t, inverted in enumerate(schedule):
        row = run_block(net, macros, "standard", (None, inverted), "scan", order, starter=begin)
        row["register"] = read_word(net, REGISTER)
        changed = t > 0 and score != 16
        if changed:
            site ^= EDITS[reg % 32 % 21]
        reg = advance(reg)
        trials = physical_reference("standard", site, inverted)
        score = sum(case[2] for case in trials)
        keys = ("register", "structure", "accepted", "trials", "retained_score", "tested_score", "terminal_cells")
        check_replay([row[key] for key in keys], [reg, site, int(changed), trials, score, score, 120],
                     f"wide native trial {t}")
        rows.append(row)
    expected = terminal(primitive, site, score)
    for i, name in enumerate(REGISTER):
        add_reference_ordinal(expected, name, reg >> i & 1, 2)
    add_reference_ordinal(expected, STARTED, 1, 2)
    assert_terminal(net, expected)
    return rows


def evidence(upstream):
    report = protocol(STUDY)
    primitive, _, _, macros, fast = modules(upstream, report["plan"]["revision"],
                                            extra=("lafont_ic_macro_builder", "ic_fast_reducer"))
    source, report["joint_archive_sha256"] = source_archive()
    winners = {w["structure"] for w in source["profiles"]["standard"]["winners"]}
    report["screen"] = screen(winners)
    report["runs"] = []
    for seed, schedule in schedules(report["screen"]):
        orders = {order: execute(primitive.Net, fast.FastNet, macros, order, seed, schedule)
                  for order in ("fifo", "lifo")}
        report["runs"].append(dict(seed=seed, schedule=schedule, orders=orders))
    return report


def verify(report, upstream):
    from .native_wide_reference import audit
    audit(report)
    check_replay(report, evidence(upstream), STUDY)
    return sum(len(run["schedule"]) for run in report["runs"])

"""Clocked native IC: a frozen read, a late goal, an isolated fixture, then three writes."""
from .causal_self_model import CELLS
from .evidence import check_replay
from .framework_native import choose, packet
from .framework_native_control import expose, pair, supply
from .framework_native_formation import replicate
from .framework_native_noise_study import normalize
from .native_bounded import erase
from .native_free_transfer import read_pair
from .native_goal_relation import AND, EQUAL, XOR, gate, tap, unary
from .stationary_native import dispatch, sense, write

STATE = CELLS+("flag",)
KEYS = ("input_x_key", "input_y_key")
EDITS = ("write_e", "write_d", "write_f")
RECORD = ("failed",)+EDITS
NOR = ((1, 0), (0, 0))
IMPLIES = ((1, 0), (1, 1))  # f or (not m), in (f,m) order


def initial(Net, macros, state):
    net = Net()
    for j, name in enumerate(STATE):
        expose(net, macros, packet(net, macros, state >> j & 1), name)
    read_pair(Net, net, STATE)
    return net


def physical(net, macros, z, relation):
    """Both fixture inputs arrive after the command. Only failure enters the learner."""
    cmd = tap(net, macros, ("F", "command"), "issued")
    g = tap(net, macros, ("F", "goal_key"), "target")
    tail = gate(net, macros, g, net.boundary("relation"), AND)
    truth = gate(net, macros, net.boundary("reference"), tail, XOR)
    failed = gate(net, macros, cmd, truth, XOR)
    expose(net, macros, tap(net, macros, failed, "failed"), "feedback")
    for source, target in (("issued", "command"), ("target", "goal_key")):
        expose(net, macros, ("F", source), target)
    supply(net, macros, "reference", z)
    supply(net, macros, "relation", relation)


def route(net, macros):
    """Compile Boolean gates, not a host-side read of the truth-table index."""
    def copies(label, size):
        return replicate(net, macros, ("F", label), size)

    def negate(value):
        return unary(net, macros, value, (1, 0))

    f0, f1, f2, old_flag = copies("flag", 4)
    m0, m1, m2, m3, saved_m = copies("model_key", 5)
    goals = copies("goal_key", 4)
    failures = copies("feedback", 3)
    equality = gate(net, macros, m0, ("F", "command"), EQUAL)
    e0, d0, eq = replicate(net, macros, equality, 3)
    change0 = gate(net, macros, gate(net, macros, f0, m1, NOR), eq, AND)
    e1, flip = replicate(net, macros, gate(net, macros, f1, m2, XOR), 2)
    d1 = gate(net, macros, f2, m3, IMPLIES)
    for i, (if_ref, if_aux) in enumerate(((e0, e1), (negate(d0), d1), (change0, negate(flip)))):
        selected = choose(net, macros, goals[i], pair(net, macros, if_ref, if_aux))
        enabled = gate(net, macros, failures[i], selected, AND)
        expose(net, macros, tap(net, macros, enabled, EDITS[i]), "enable"+str(i))
    expose(net, macros, saved_m, "old_model")
    expose(net, macros, goals[-1], "old_goal")
    expose(net, macros, old_flag, "flag")


def commit(net, macros):
    write(net, macros, "e", ("F", KEYS[0]), ("F", KEYS[1]), ("F", "enable0"))
    write(net, macros, "d", ("F", "old_model"), ("F", "old_goal"), ("F", "enable1"))
    toggled = gate(net, macros, ("F", "flag"), ("F", "enable2"), XOR)
    expose(net, macros, toggled, "flag")


def tick(Net, macros, net, body, goal, z, relation, last):
    lengths = []

    def cut(names):
        lengths.append(len(normalize(net, last=last)))
        return read_pair(Net, net, names)

    sense(net, macros)
    for k, value in zip(("input_x", "input_y"), divmod(body, 2)):
        supply(net, macros, k, value)
    old = cut(STATE+KEYS+("m",))

    dispatch(net, macros)
    supply(net, macros, "late_goal", goal)
    announced = STATE+KEYS+("model_key", "goal_key", "command")
    command = cut(announced)
    check_replay(command[:-1], old+[goal], "goal arrives after immutable code")

    physical(net, macros, z, relation)
    feedback = cut(announced+("failed", "feedback"))
    check_replay(feedback, command+[feedback[-1]]*2, "fixture boundary")

    route(net, macros)
    flags = cut(STATE+KEYS+("old_model", "old_goal")+RECORD+("enable0", "enable1", "enable2"))
    check_replay(flags, command[:-1]+[feedback[-1]]+flags[-3:]*2, "saved addresses and edit taps")

    commit(net, macros)
    updated = cut(STATE+RECORD)
    check_replay(updated[-4:], flags[-7:-3], "copies of enable lines preserved")
    for name in RECORD:
        erase(net, macros, name)
    check_replay(cut(STATE), updated[:9], "no side channel after cleanup")
    return command+updated, lengths

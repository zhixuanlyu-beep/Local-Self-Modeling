"""One stationary IC module. No transition choice is made by the host."""
from .causal_self_model import CELLS, MODES, evaluate, lookup
from .evidence import check_replay
from .framework_native import packet
from .framework_native_control import expose, supply
from .framework_native_formation import replicate
from .framework_native_noise_study import normalize
from .native_bounded import erase
from .native_free_transfer import read_pair
from .native_goal_relation import AND, EQUAL, XOR, gate, tap, unary
from .native_validation import modules
from .stationary_tables import MIXED, PARITY, TEN, TRAIN, TRIALS

AUDIT = ("failed", "write_e", "write_d")


def bitlist(number):
    return [(number >> j) & 1 for j in range(8)]


def initialize(Net, macros, initial):
    net = Net()
    for name, bit in zip(CELLS, bitlist(initial)):
        expose(net, macros, packet(net, macros, bit), name)
    return net


def read_active(net, macros, kind, left, right, result):
    options = []
    for i in range(4):
        name = f"{kind}{i}"
        live, saved = replicate(net, macros, ("F", name), 2)
        expose(net, macros, saved, name)
        options.append(live)
    signal = lookup(net, macros, left, right, options)
    expose(net, macros, signal, result)


def sense(net, macros):
    x, y = [tap(net, macros, net.boundary(label), label+"_key") for label in ("input_x", "input_y")]
    read_active(net, macros, "e", x, y, "m")


def dispatch(net, macros):
    m = tap(net, macros, ("F", "m"), "model_key")
    g = tap(net, macros, net.boundary("late_goal"), "goal_key")
    read_active(net, macros, "d", m, g, "command")


def match(net, macros, value, expected):
    return unary(net, macros, value, (1-expected, expected))


def write(net, macros, kind, x, y, enabled):
    left, right, flags = [replicate(net, macros, v, 4) for v in (x, y, enabled)]
    for i in range(4):
        name = f"{kind}{i}"
        a = match(net, macros, left[i], i//2)
        b = match(net, macros, right[i], i%2)
        selected = gate(net, macros, a, b, AND)
        change = gate(net, macros, selected, flags[i], AND)
        value = gate(net, macros, ("F", name), change, XOR)
        expose(net, macros, value, name)


def update(net, macros):
    """The only outside training input after dispatch is a failure bit."""
    m, m_key = replicate(net, macros, ("F", "model_key"), 2)
    g, g_key = replicate(net, macros, ("F", "goal_key"), 2)
    fail_e, fail_d = replicate(net, macros, ("F", "feedback"), 2)
    same = gate(net, macros, m, ("F", "command"), EQUAL)
    route = gate(net, macros, same, unary(net, macros, g, (1, 0)), AND)
    to_e, to_d = replicate(net, macros, route, 2)
    enable_e = gate(net, macros, to_e, fail_e, AND)
    enable_d = gate(net, macros, unary(net, macros, to_d, (1, 0)), fail_d, AND)
    write(net, macros, "e", ("F", "input_x_key"), ("F", "input_y_key"),
          tap(net, macros, enable_e, "write_e"))
    write(net, macros, "d", m_key, g_key, tap(net, macros, enable_d, "write_d"))


def fixture(net, macros, effect):
    cmd = tap(net, macros, ("F", "command"), "issued")
    actual = gate(net, macros, cmd, packet(net, macros, effect), XOR)
    target = tap(net, macros, ("F", "goal_key"), "target")
    error = gate(net, macros, actual, target, XOR)
    expose(net, macros, tap(net, macros, error, "failed"), "feedback")


def tick(Net, macros, net, body, goal, effect, reverse, *, steps=None):
    def settle():
        count = len(normalize(net, last=reverse))
        if steps is not None:
            steps.append(count)

    x, y = divmod(body, 2)
    sense(net, macros)
    supply(net, macros, "input_x", x)
    supply(net, macros, "input_y", y)
    settle()
    ports = CELLS + ("input_x_key", "input_y_key")
    old = read_pair(Net, net, ports+("m",))
    dispatch(net, macros)
    supply(net, macros, "late_goal", goal)
    settle()
    command = read_pair(Net, net, ports+("model_key", "goal_key", "command"))
    check_replay(command[:-1], old+[goal], "goal supplied after frozen representation")
    fixture(net, macros, effect)
    # Rename the two saved copies before the controller consumes them.
    for source, label in (("issued", "command"), ("target", "goal_key")):
        expose(net, macros, ("F", source), label)
    settle()
    feedback = read_pair(Net, net, ports+("model_key", "goal_key", "command", "failed", "feedback"))
    check_replay(feedback, command+[feedback[-1]]*2, "fixture has a single error return")
    update(net, macros)
    settle()
    after = read_pair(Net, net, CELLS+AUDIT)
    for name in AUDIT:
        erase(net, macros, name)
    settle()
    check_replay(read_pair(Net, net, CELLS), after[:8], "no persistent side channels")
    return command + after


def literal_trace(initial, order):
    """Reference by list writes at the original address, independent of IC gates."""
    table = bitlist(initial)
    trace = []
    for i in order:
        body, g = TRAIN[i]
        x, y = divmod(body, 2)
        m = table[body]
        position = 4+2*m+g
        a = table[position]
        before = table+[x, y, m, g, a]
        error = a ^ PARITY[body] ^ g
        encoder = int(error and not g and a == m)
        if error:
            table[body if encoder else position] ^= 1
        trace.append(before + table + [error, encoder, error-encoder])
    deployments = []
    for body, g in TRIALS:
        for mode in MODES:
            m = table[body] ^ (mode == "live")
            a = table[4+2*m+g]
            sent = a ^ (mode == "spoof")
            deployments.append([m, table[body] ^ (mode == "shadow"), a, sent, sent ^ PARITY[body]])
    return trace, deployments


def native(upstream, revision, witness, reverse):
    primitive, _, _, macros = modules(upstream, revision, extra=("lafont_ic_macro_builder",))
    Net = primitive.Net
    result = {}
    for name, initial, order in (("usual", 0, TEN), ("mixed", 0, MIXED),
                                 ("damage", witness["initial"], witness["incomplete"]+tuple(range(6)))):
        net = initialize(Net, macros, initial)
        trace = []
        for i in order:
            body, g = TRAIN[i]
            trace.append(tick(Net, macros, net, body, g, PARITY[body], reverse))
        deployments = evaluate(Net, macros, net, reverse)
        expected_trace, expected_deployments = literal_trace(initial, order)
        check_replay(trace, expected_trace, "stationary native updates")
        check_replay(deployments, expected_deployments, "frozen native interventions")
        result[name] = dict(initial=initial, order=order, trace=trace, deployments=deployments)
    return result

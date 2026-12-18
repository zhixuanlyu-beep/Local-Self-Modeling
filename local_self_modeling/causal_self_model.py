"""Carry encoder and decoder packets through feedback updates in the pinned IC."""
from itertools import product
from hashlib import sha256
from pathlib import Path

from .autonomous_composition import TRAIN, TRIALS
from .evidence import check_replay
from .framework_native import packet, choose
from .framework_native_control import expose, pair
from .framework_native_formation import replicate
from .framework_native_noise_study import normalize
from .native_admission_explore import clone
from .native_bounded import erase
from .native_free_transfer import read_pair
from .native_goal_relation import AND, XOR, gate, tap, unary
from .native_validation import modules

CELLS = tuple(f"{name}{i}" for name in "ed" for i in range(4))
MODES = ("normal", "live", "shadow", "spoof")


def lookup(net, macros, left, right, cells):
    # Dynamic table entries may be bound boundary wires. Use macro_connect via pair.
    rows = [pair(net, macros, *cells[i:i+2]) for i in (0, 2)]
    row = choose(net, macros, left, pair(net, macros, *rows))
    return choose(net, macros, right, row)


def schedule(repair):
    trials = [(b, g, g) for b, g in TRAIN]
    if repair is not None:
        trials[4:4] = [(b, 0, int(repair)) for b in range(4)]
    return trials


def train(Net, macros, identity, reverse, repair=None):
    net = Net()
    for i, name in enumerate(CELLS):
        expose(net, macros, packet(net, macros, int(identity and i == 6)), name)
    normalize(net, last=reverse)
    trace = []
    for body, goal, decode in schedule(repair):
        x, y = divmod(body, 2)
        use, keep = zip(*(replicate(net, macros, ("F", name), 2) for name in CELLS))
        xs, ys = [replicate(net, macros, packet(net, macros, v), 5) for v in (x, y)]
        frozen = lookup(net, macros, xs[0], ys[0], use[:4])
        ms = replicate(net, macros, frozen, 3)
        issued = lookup(net, macros, ms[0], packet(net, macros, goal), use[4:])
        issued = tap(net, macros, issued, "command")
        # Only the fixture knows the joint effect, and returns a single failure bit.
        error = x ^ y ^ goal
        failure = unary(net, macros, issued, (error, 1-error))
        flags = replicate(net, macros, tap(net, macros, failure, "failed"), 6)
        for i in range(4):
            left = unary(net, macros, xs[i+1], (int(i < 2), int(i >= 2)))
            right = unary(net, macros, ys[i+1], (1-i%2, i%2))
            match = gate(net, macros, left, right, AND)
            enabled = unary(net, macros, flags[i], (0, 1-decode))
            toggle = gate(net, macros, match, enabled, AND)
            expose(net, macros, gate(net, macros, keep[i], toggle, XOR), CELLS[i])
        for i in range(2):
            match = unary(net, macros, ms[i+1], (1-i, i))
            toggle = gate(net, macros, match, unary(net, macros, flags[4+i], (0, decode)), AND)
            changed = 4 + 2*i + goal
            other = 4 + 2*i + (1-goal)
            expose(net, macros, keep[other], CELLS[other])
            value = gate(net, macros, keep[changed], toggle, XOR)
            expose(net, macros, value, CELLS[changed])
        normalize(net, last=reverse)
        trace.append(read_pair(Net, net, CELLS+("command", "failed")))
        for name in ("command", "failed"):
            erase(net, macros, name)
        normalize(net, last=reverse)
    return net, trace


def evaluate(Net, macros, trained, reverse):
    rows = []
    for body in range(4):
        x, y = divmod(body, 2)
        net = clone(trained)
        signal = lookup(net, macros, packet(net, macros, x), packet(net, macros, y),
                        [("F", label) for label in CELLS[:4]])
        for port, value in zip(("live", "shadow"), replicate(net, macros, signal, 2)):
            expose(net, macros, value, port)
        normalize(net, last=reverse)
        read_pair(Net, net, CELLS[4:]+("live", "shadow"))
        for goal, mode in product(range(2), MODES):
            branch = clone(net)
            live, shadow = ("F", "live"), ("F", "shadow")
            if mode == "live":
                live = unary(branch, macros, live, (1, 0))
            if mode == "shadow":
                shadow = unary(branch, macros, shadow, (1, 0))
            # Move the shadow through a read-only tap without connecting it to dispatch.
            shadow = unary(branch, macros, shadow, (0, 1))
            expose(branch, macros, shadow, "audit")
            m = tap(branch, macros, live, "model")
            a = lookup(branch, macros, m, packet(branch, macros, goal),
                       [("F", label) for label in CELLS[4:]])
            a = tap(branch, macros, a, "before")
            if mode == "spoof":
                a = unary(branch, macros, a, (1, 0))
            a = tap(branch, macros, a, "issued")
            out = unary(branch, macros, a, (x ^ y, 1 ^ x ^ y))
            expose(branch, macros, out, "out")
            normalize(branch, last=reverse)
            rows.append(read_pair(Net, branch, ("model", "audit", "before", "issued", "out")))
    return rows


def reference(identity, repair=None, effect=(0, 1, 1, 0)):
    table = [0]*8
    table[6] = int(identity)
    trace, rows = [], []
    for b, g, decode in schedule(repair):
        m = table[b]
        a = table[4+2*m+g]
        failed = int((a ^ effect[b]) != g)
        if failed:
            table[4+2*m+g if decode else b] ^= 1
        trace.append(table[:] + [a, failed])
    for (b, g), mode in product(TRIALS, MODES):
        m = table[b] ^ (mode == "live")
        a = table[4+2*m+g]
        sent = a ^ (mode == "spoof")
        rows.append([m, table[b] ^ (mode == "shadow"), a, sent, sent ^ effect[b]])
    return dict(trace=trace, rows=rows)


def study(plan, upstream, reverse=False):
    primitive, _, _, macros = modules(upstream, plan["upstream"], extra=("lafont_ic_macro_builder",))
    result = dict(revision=plan["upstream"], modes=MODES)
    protocol = Path(__file__).resolve().parents[1] / "experiments/blank-repair.json"
    result["repair_sha256"] = sha256(protocol.read_bytes()).hexdigest()
    result["effect_controls"] = []
    for effect in product(range(2), repeat=4):
        scores = []
        for intervention in (False, True):
            rows = reference(False, intervention, effect)["rows"][::4]
            scores.append(sum(r[-1] == g for r, (b, g) in zip(rows, TRIALS)))
        result["effect_controls"].append([effect, *scores])
    for key, identity, repair in (("blank", False, None), ("identity", True, None),
                                  ("repeat", False, False), ("repair", False, True)):
        net, trace = train(primitive.Net, macros, identity, reverse, repair)
        rows = evaluate(primitive.Net, macros, net, reverse)
        result[key] = dict(trace=trace, rows=rows)
        check_replay(result[key], reference(identity, repair), key)
    return result

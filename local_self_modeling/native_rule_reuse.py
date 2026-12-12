"""Run the evolving acquisition rules from a single delta-replicated template."""

from dataclasses import dataclass
from hashlib import sha256
from typing import Callable
from random import Random

from .evidence import check_replay
from .framework_native import packet
from .framework_native_control import expose, supply
from .framework_native_exploration_study import add_reference_ordinal
from .framework_native_queue_control import pack, unpack
from .joint_emergence import ROOT, protocol
from .native_admission_explore import rooted
from .native_bounded import erase
from .native_joint_emergence import STATE, observed, read_word, reduce
from .native_reusable_controller import (
    TEMPLATE, WORK, copying_request, inspect_principal_tree, package_shape, pairing_count,
)
from .native_rule_formation import EARLY, LATE, construct, expected
from .native_validation import modules
from .receipt_retention import TASKS
from .validation import read_validation

STUDY = "native-rule-reuse"
TASK = ("actuator", "goal")


@dataclass(frozen=True)
class Recipe:
    state: tuple
    late: tuple
    width: int
    build: Callable
    oracle: Callable
    drift: tuple = ()

    @property
    def inputs(self):
        return tuple("in." + name for name in self.state)

    @property
    def body(self):
        return ("body0", "body1", *(f"noise{i}" for i in range(self.width)), *self.drift)

    @property
    def ports(self):
        return (*self.inputs, *self.state, *self.body, *TASK, *EARLY, *self.late)


PLAIN = Recipe(STATE, LATE, 18, construct, lambda word, task, noise, drift: expected(word, task, noise))


def compile_once(Net, macros, recipe):
    net = Net()
    for name, label in zip(recipe.state, recipe.inputs):
        net.link(net.boundary(name), net.boundary(label))
    recipe.build(net, macros)
    reduce(net, "fifo")
    check_replay(sorted(name for _, name in net.free), sorted(recipe.ports), "rule template ports")
    root = pack(net, macros, (("F", name) for name in recipe.ports))
    expose(net, macros, root, TEMPLATE)
    net.check()
    inspect_principal_tree(net)
    return net


def activate(net, macros, task, noise, recipe, drift):
    opened = dict(zip(recipe.ports, unpack(net, macros, ("F", WORK), len(recipe.ports))))
    for name, label in zip(recipe.state, recipe.inputs):
        macros.macro_connect(net, ("F", name), opened[label])
        expose(net, macros, opened[name], name)
    digits = (*task[:2], *(int(i == noise) for i in range(recipe.width)), *drift)
    for name, digit in zip(recipe.body, digits):
        macros.macro_connect(net, opened[name], packet(net, macros, digit))
    for name in (*TASK, *EARLY, *recipe.late):
        expose(net, macros, opened[name], name)


def execute(Net, primitive, macros, order, seed, length, baseline=None, *,
            recipe=PLAIN, start=0, inversion=(), noise_stream=None):
    net = compile_once(Net, macros, recipe)
    retained = 3 * len(recipe.state)
    digest, size = package_shape(net)
    pairs = pairing_count(net)
    for i, name in enumerate(recipe.state):
        expose(net, macros, packet(net, macros, (start >> i) & 1), name)
    rng = Random(seed)
    stream = [rng.randrange(recipe.width) for _ in range(length)] if noise_stream is None else list(noise_stream)
    if len(stream) != length or any(type(bit) is not int or not 0 <= bit < recipe.width for bit in stream):
        raise ValueError("invalid exogenous noise schedule")
    rows = []
    word = start
    for t, noise in enumerate(stream):
        task = TASKS[t % 16]
        copying_request(net, macros)
        peak = len(net.nodes)
        for _ in range(size + pairs):
            active = net.next_active() if order == "fifo" else next(reversed(net._active_pairs))
            net.reduce(*active)
            peak = max(peak, len(net.nodes))
        net.check()
        check_replay(bool(net.active()), False, "finished delta request")
        check_replay(len(net.nodes), 2 * size + retained, "two complete recipes")
        drift = (inversion[t],) if inversion else ()
        activate(net, macros, task, noise, recipe, drift)
        a, first = reduce(net, order)
        early = [observed(net, name) for name in EARLY]
        for name, digit in zip(TASK, task[2:]):
            supply(net, macros, name, digit)
        b, second = reduce(net, order)
        late = [observed(net, name) for name in recipe.late]
        for name in (*EARLY, *recipe.late):
            erase(net, macros, name)
        c, third = reduce(net, order)
        before, after, word = recipe.oracle(word, task, noise, drift)
        actual = [noise, early, late, read_word(net, recipe.state)]
        check_replay(actual, [noise, before, after, word], "replicated rule tables")
        if baseline is not None:
            check_replay(actual, baseline[t][:4], "agreement with reinstalled controller")
        check_replay(package_shape(net), (digest, size), "retained recipe")
        check_replay([net.cycles, len(net.nodes)], [0, size + retained], "no detached rule cells")
        target = primitive()
        for i, name in enumerate(recipe.state):
            add_reference_ordinal(target, name, (word >> i) & 1, 2)
            check_replay(rooted(net, net.adj["F", name][0])[0], rooted(target, target.adj["F", name][0])[0],
                         "persistent rule packet")
        rows.append([*actual, size + pairs + a + b + c, max(peak, first, second, third), len(net.nodes)])
    return dict(recipe=digest, cells=size, pairs=pairs, rows=rows)


def evidence(upstream):
    report = protocol(STUDY)
    path = ROOT / "results" / "native-rule-formation.json.gz"
    prior = read_validation(path)
    report["source_sha256"] = sha256(path.read_bytes()).hexdigest()
    primitive, _, _, macros, fast = modules(upstream, report["plan"]["revision"],
                                            extra=("lafont_ic_macro_builder", "ic_fast_reducer"))
    report["runs"] = []
    for index, (seed, length) in enumerate(((9, 44), (0, 32))):
        source = prior["runs"][index]
        check_replay(source["seed"], seed, "fixed replay schedule")
        orders = {order: execute(fast.FastNet, primitive.Net, macros, order, seed, length, source["orders"][order])
                  for order in ("fifo", "lifo")}
        report["runs"].append(dict(seed=seed, orders=orders))
    return report


def verify(report, upstream):
    check_replay(report, evidence(upstream), STUDY)
    return sum(len(run["orders"]["fifo"]["rows"]) for run in report["runs"])

"""Pinned primitive-IC counterpart for the retained two-stage interface."""

from copy import deepcopy
from itertools import product

from .framework import BITS, CONTEXTS, SLOTS, BodyEpisode, acquire, assemble, fields
from .framework_reference import course
from .native_validation import modules


def packet(net, macros, bit, arity=2):
    selector = macros.build_selector(net, arity, 1 + bit)
    frame = macros.build_M(net, 2)
    for slot, port in zip(frame.auxiliaries, (selector.principal, selector.auxiliaries[0])):
        macros.macro_connect(net, slot, port)
    return frame.principal


def choose(net, macros, bit, menu):
    unpack = macros.build_M_star(net, 2)
    macros.macro_connect(net, bit, unpack.principal)
    macros.macro_connect(net, unpack.auxiliaries[0], menu)
    return unpack.auxiliaries[1]


def bit_menu(net, macros, bits):
    return macros.build_menu(net, [packet(net, macros, bit) for bit in bits]).principal


def expected(Net, macros, outputs):
    net = Net()
    for name, bit in outputs.items():
        net.link(packet(net, macros, bit), net.boundary(name))
    net.check()
    return net


def inspect(initial, target, primitive, execution, limits):
    initial.check()
    space = execution.explore(initial, **limits)
    stats = space.summary()
    failed = next((index for index in space.terminal_ids
                   if not primitive.isomorphic(space.states[index], target)), None)
    whole = stats["all_executions_terminate"] and bool(space.terminal_ids)
    status = ("incomplete" if not space.complete else
              "verified" if whole and failed is None else "counterexample")
    index = failed if failed is not None else next(iter(space.terminal_ids), None)
    trace = None if index is None else [list(pair) for pair in space.trace_to(index)]
    if trace is not None:
        replay = deepcopy(initial)
        for pair in trace:
            if tuple(pair) not in replay.active():
                raise ValueError("native witness selected an inactive pair")
            replay.reduce(*pair)
        if replay.active() or not primitive.isomorphic(replay, space.states[index]):
            raise ValueError("native terminal witness does not replay")
    return {"status": status, "statistics": stats, "trace": trace}, (
        deepcopy(space.states[index]) if status == "verified" else None
    )


def project_wiring(candidate):
    socket, first, second, lookup = fields(candidate)
    invert = lookup & 1
    if (first, second) not in ((1, 2), (3, 1)):
        raise ValueError("the native comparison only lowers a certified two-pulse shift")
    for a, b, actuator in product(BITS, repeat=3):
        pulse_by_slot = (b, a) if (first, second) == (1, 2) else (a, b)
        index = 4 * pulse_by_slot[0] + 2 * pulse_by_slot[1] + actuator
        if (lookup >> index & 1) != ((a, b)[actuator] ^ invert):
            raise ValueError("accepted lookup is outside the certified native selector fragment")
    return socket, invert


def acquisition(primitive, macros, pulses, actuator, invert):
    net = primitive.Net()
    signal = choose(net, macros, packet(net, macros, actuator), bit_menu(net, macros, pulses))
    if invert:
        signal = choose(net, macros, signal, bit_menu(net, macros, (1, 0)))
    copy = net.cell("d")
    macros.macro_connect(net, signal, (copy, 0))
    net.link((copy, 1), net.boundary("MODEL"))
    net.link((copy, 2), net.boundary("DISPATCH"))
    return net


def dispatch(net, macros, router, target, override):
    stage = ("F", "DISPATCH")
    if override:
        stage = choose(net, macros, stage, bit_menu(net, macros, (1, 0)))
    menus = macros.build_menu(net, [bit_menu(net, macros, router[i:i + 2]) for i in (0, 2)])
    row = choose(net, macros, stage, menus.principal)
    command = choose(net, macros, packet(net, macros, target), row)
    macros.macro_connect(net, command, net.boundary("COMMAND"))


def native_report(upstream, plan, accepted):
    primitive, _, execution, macros = modules(upstream, plan["revision"], extra=("lafont_ic_macro_builder",))
    limits = {key: plan[key] for key in ("max_states", "max_transitions", "max_cells")}
    frozen, seen_acquisitions, phases, configurations = {}, {}, [], []
    routers = {}
    for profile, row in accepted.items():
        representatives = {}
        for candidate, routing in row.items():
            orientation = course(profile, candidate, (0, 0, 0, 0))[0]
            representatives.setdefault(orientation, (candidate, routing))
        if set(representatives) != {0, 1}:
            raise ValueError("both proven model polarities must be present")
        for orientation, (candidate, router) in representatives.items():
            socket, invert = project_wiring(candidate)
            if orientation in routers and routers[orientation] != router:
                raise ValueError("retained routers disagree for the same polarity")
            routers[orientation] = router
            configurations.append([profile, candidate, orientation])
            for first, second, actuator in product(BITS, repeat=3):
                context = first, second, actuator, 0
                episode = BodyEpisode(profile, context)
                pulses = tuple(episode.pulse(socket) for _ in BITS)
                key = pulses, actuator, invert
                bit, _ = course(profile, candidate, context)
                if key not in seen_acquisitions:
                    desired = expected(primitive.Net, macros, {"MODEL": bit, "DISPATCH": bit})
                    seen_acquisitions[key] = inspect(
                        acquisition(primitive, macros, pulses, actuator, invert),
                        desired, primitive, execution, limits,
                    )
                proof, net = seen_acquisitions[key]
                phases.append({"profile": profile, "candidate": candidate, "body": [first, second],
                               "actuator": actuator, "pulses": list(pulses), "signal": bit, **proof})
                if net is not None:
                    frozen.setdefault((orientation, bit), net)

    routing, observed = [], {}
    for orientation, bit, goal, override in product(BITS, repeat=4):
        key = orientation, bit, goal, override
        if (orientation, bit) not in frozen:
            routing.append({"input": list(key), "status": "unavailable"})
            continue
        graph = deepcopy(frozen[orientation, bit])
        dispatch(graph, macros, routers[orientation], goal, override)
        correct = bit ^ orientation ^ goal ^ override
        target = expected(primitive.Net, macros, {"MODEL": bit, "COMMAND": correct})
        proof, terminal = inspect(graph, target, primitive, execution, limits)
        if terminal is not None:
            matches = [
                command for command in BITS
                if primitive.isomorphic(terminal, expected(primitive.Net, macros,
                                                            {"MODEL": bit, "COMMAND": command}))
            ]
            if len(matches) != 1:
                raise ValueError("native command did not have a unique port-level decoding")
            observed[key] = matches[0]
        routing.append({"input": list(key), **proof, "command": observed.get(key)})

    physical = []
    for profile, candidate, orientation in configurations:
        for context in CONTEXTS:
            bit, _ = course(profile, candidate, context)
            if any((orientation, bit, context[3], flip) not in observed for flip in BITS):
                continue
            normal, override = (observed[orientation, bit, context[3], flip] for flip in BITS)
            episode = BodyEpisode(profile, context)
            # A boundary consumer executes the commands emitted by the native graphs.
            signal = acquire(assemble(candidate, SLOTS), episode, BITS)
            episode.reveal(signal)
            physical.append({
                "profile": profile, "candidate": candidate, "context": list(context),
                "command": normal, "outcome": episode.act(normal).outcome,
                "overridden_command": override, "overridden_outcome": episode.act(override).outcome,
            })
    return {"acquisition": phases, "routing": routing, "physical": physical}

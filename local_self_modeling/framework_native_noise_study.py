"""Verify native frame decoding and its direct connection to native control."""

from hashlib import sha256
from itertools import combinations_with_replacement, product
from pathlib import Path

from . import framework_native_control as control
from . import framework_native_noise as frame
from .evidence import check_replay
from .framework import BITS, CAPACITY, CONTEXTS
from .framework_drift_study import load
from .framework_native import project_wiring
from .framework_native_admission_study import reference_graph, retained_routers
from .framework_native_control_study import bit_at
from .framework_noise import FRAME_SIZE
from .framework_noise_study import EvidenceDigest, placements, reference_word
from .framework_reference import course
from .framework_study import accepted
from .native_admission_explore import clone, fingerprint, weight
from .native_validation import modules
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "framework-native-noise.json"
PROFILES = "standard", "repaired"
PENDING = "pending"
FRAME = "frame"
ACQUIRE = "acquisition"
VERIFY = "guard"
POSITIONS = tuple(range(FRAME_SIZE))


def normalize(net, *, last=False, observe=None):
    net.check()
    trace = []
    rank = weight(net)
    check_replay(set(net.nodes.values()) <= {"g", "e"}, True, "terminating native fragment")
    if observe is not None:
        observe(net)
    while choices := net.active():
        redex = choices[-1 if last else 0]
        net.reduce(*redex)
        next_rank = weight(net)
        if next_rank >= rank:
            raise ValueError("gamma/epsilon reduction did not decrease the termination measure")
        rank = next_rank
        trace.append(redex)
        if observe is not None:
            observe(net)
    return trace


def matchings(ports):
    if not ports:
        yield ()
        return
    first, *rest = ports
    for remaining in matchings(rest):
        yield ((first, None), *remaining)
    for index, second in enumerate(rest):
        for remaining in matchings(rest[:index] + rest[index + 1:]):
            yield ((first, second), *remaining)


def diamonds(Net):
    results = EvidenceDigest()
    rules = ("g", "g"), ("g", "e"), ("e", "e")
    for first, second in combinations_with_replacement(rules, 2):
        template = Net()
        kinds = first + second
        cells = [template.cell(kind) for kind in kinds]
        redexes = (cells[0], cells[1]), (cells[2], cells[3])
        for a, b in redexes:
            template.link((a, 0), (b, 0))
        auxilia = [(cell, index) for cell, kind in zip(cells, kinds) if kind == "g" for index in (1, 2)]
        for wiring in matchings(auxilia):
            net = clone(template)
            for a, b in wiring:
                net.link(a, b if b is not None else net.boundary(f"{a[0]}.{a[1]}"))
            endpoints = []
            for order in (redexes, redexes[::-1]):
                candidate = clone(net)
                for redex in order:
                    check_replay(redex in candidate.active(), True, "other principal pair stays active")
                    candidate.reduce(*redex)
                endpoints.append(fingerprint(candidate))
            check_replay(*endpoints, "all auxiliary contexts commute up to exact port wiring")
            results.record([kinds, wiring, endpoints[0]])
    return results.summary()


def reference_decode(word):
    if word.count(None) > 1:
        return 0, 1, None
    candidates = [bit for bit in BITS if sum(observed not in (None, bit) for observed in word) <= 1]
    return (1, 0, candidates[0]) if len(candidates) == 1 else (0, 0, None)


def result_graph(Net, outputs):
    graph = reference_graph(Net, {label: (bit,) for label, bit in outputs.items() if bit is not None})
    for label, bit in outputs.items():
        if bit is None:
            graph.link(graph.boundary(label), (graph.cell("e"), 0))
    graph.check()
    return graph


def assert_terminal(net, desired):
    check_replay(fingerprint(net), fingerprint(desired), "native port normal form matches independent reference")


def feed(net, macros, prefix, word):
    for position, symbol in enumerate(word):
        if symbol != PENDING:
            frame.supply_sample(net, macros, prefix, position, symbol)


def complete_frames(primitive, execution, macros, orders):
    template = primitive.Net()
    frame.attach_decoder(template, macros, FRAME)
    labels = frame.outputs(FRAME)
    whole, partial = EvidenceDigest(), EvidenceDigest()
    decoded = {}
    witness = None
    for word in product(frame.SYMBOLS, repeat=FRAME_SIZE):
        values = reference_decode(word)
        expected = result_graph(primitive.Net, dict(zip(labels, values)))
        traces = []
        for last in (False, True):
            graph = clone(template)
            feed(graph, macros, FRAME, word)
            trace = normalize(graph, last=last)
            assert_terminal(graph, expected)
            traces.append(trace)
            if word == (0, None, 1, 0) and not last:
                original = clone(template)
                feed(original, macros, FRAME, word)
                assert_terminal(execution.replay(original, trace), expected)
                check_replay(primitive.isomorphic(graph, expected), True, "upstream terminal isomorphism")
                witness = {"word": word, "trace": trace}
        for order in orders:
            graph = clone(template)
            streamed = []
            for position in order:
                frame.supply_sample(graph, macros, FRAME, position, word[position])
                streamed.append(normalize(graph))
                if len(streamed) < FRAME_SIZE:
                    check_replay([bit_at(graph, label) for label in labels], [None] * len(labels),
                                 "stream has no early frame output")
            assert_terminal(graph, expected)
            traces.append(streamed)
        decoded[word] = tuple(bit_at(graph, label) for label in labels)
        check_replay(decoded[word], values, "native frame release agrees with reference")
        whole.record([word, values, traces])

    for word in product((*frame.SYMBOLS, PENDING), repeat=FRAME_SIZE):
        if PENDING not in word:
            continue
        graph = clone(template)
        feed(graph, macros, FRAME, word)
        trace = normalize(graph)
        check_replay([bit_at(graph, label) for label in labels], [None] * len(labels),
                     "every incomplete assignment withholds all outputs")
        open_ports = {("F", frame.slot(FRAME, index)) for index in POSITIONS if word[index] == PENDING}
        check_replay(graph.free, open_ports | {("F", label) for label in labels}, "missing slots remain open")
        partial.record([word, trace])
    return {"complete_words": whole.summary(), "partial_words": partial.summary()}, decoded, witness


def acquisition(Net, macros, word, invert):
    net = Net()
    frame.attach_decoder(net, macros, ACQUIRE)
    control.freeze_pulse(net, macros, ("F", frame.outputs(ACQUIRE)[2]), invert)
    feed(net, macros, ACQUIRE, word)
    normalize(net)
    return net


def control_ending(net, macros, word):
    control.prepare_guard(net, macros)
    frame.attach_decoder(net, macros, VERIFY)
    macros.macro_connect(net, ("F", control.CURRENT), ("F", frame.outputs(VERIFY)[2]))
    feed(net, macros, VERIFY, word)
    return normalize(net)


def source_word(bit, placement, size=FRAME_SIZE):
    return tuple(reference_word([bit] * size, *placement))


def literal_controls(Net, macros, routers):
    cases, invalid = [], []
    acquisition_flags = dict(zip(frame.outputs(ACQUIRE)[:2], (1, 0)))
    guard_flags = dict(zip(frame.outputs(VERIFY)[:2], (1, 0)))
    for profile, effect, invert, goal, current in product(PROFILES, BITS, BITS, BITS, BITS):
        sensor_invert = int(profile == "repaired")
        # Both inputs genuinely contain one wrong reading and an erasure.
        word = source_word(effect ^ sensor_invert, (0, 1))
        net = acquisition(Net, macros, word, invert)
        model = effect ^ sensor_invert ^ invert
        assert_terminal(net, result_graph(Net, {**acquisition_flags, control.MODEL: model, control.DISPATCH: model}))
        control.prepare_readout(net, macros, routers[sensor_invert ^ invert])
        normalize(net)
        check_replay(bit_at(net, control.COMMAND), None, "goal supplied only after native freeze")
        control.supply(net, macros, control.GOAL, goal)
        normalize(net)
        command = effect ^ goal
        assert_terminal(net, result_graph(Net, {**acquisition_flags, control.MODEL: model,
                                                control.PREDICTED: effect, control.COMMAND: command}))
        guard_word = source_word(current, (2, 3))
        trace = control_ending(net, macros, guard_word)
        permitted = current == effect
        outcome = goal if permitted else None
        assert_terminal(net, result_graph(Net, {**acquisition_flags, **guard_flags, control.MODEL: model,
                                                control.STATUS: int(permitted), control.OUTCOME: outcome}))
        cases.append({"input": [profile, effect, invert, goal, current], "words": [word, guard_word],
                      "model": model, "command": command, "authorized": int(permitted), "outcome": outcome,
                      "guard_steps": len(trace)})

    for word in ((0, 0, 1, 1), (None, None, 0, 1)):
        failure = reference_decode(word)[:2]
        net = acquisition(Net, macros, word, 0)
        control.prepare_readout(net, macros, routers[0])
        control.supply(net, macros, control.GOAL, 0)
        normalize(net)
        check_replay(bit_at(net, control.MODEL), None, "invalid acquisition releases no model")
        check_replay(bit_at(net, control.COMMAND), None, "invalid acquisition releases no command")
        check_replay(tuple(bit_at(net, label) for label in frame.outputs(ACQUIRE)[:2]), failure,
                     "acquisition failure stays visible")
        invalid.append({"phase": ACQUIRE, "word": word, "frame_flags": failure})

        net = acquisition(Net, macros, (0, 0, 0, 0), 0)
        control.prepare_readout(net, macros, routers[0])
        control.supply(net, macros, control.GOAL, 0)
        normalize(net)
        control_ending(net, macros, word)
        check_replay(bit_at(net, control.STATUS), None, "invalid current frame releases no authorization")
        check_replay(bit_at(net, control.OUTCOME), None, "invalid current frame releases no outcome")
        check_replay(tuple(bit_at(net, label) for label in frame.outputs(VERIFY)[:2]), failure,
                     "guard failure stays visible")
        invalid.append({"phase": VERIFY, "word": word, "frame_flags": failure})
    return cases, invalid


def fault_pairs(decoded, cases):
    lookup = {tuple(row["input"]): row for row in cases}
    stable, changed = EvidenceDigest(), EvidenceDigest()
    faults = placements(FRAME_SIZE)
    for (profile, effect, invert, goal, current), first, second in product(lookup, faults, faults):
        raw = effect ^ int(profile == "repaired")
        word, guard_word = source_word(raw, first), source_word(current, second)
        check_replay(decoded[word], (1, 0, raw), "all acquisition placements share the native pulse")
        check_replay(decoded[guard_word], (1, 0, current), "all current placements share the native current bit")
        row = lookup[profile, effect, invert, goal, current]
        summary = stable if effect == current else changed
        summary.record([row["input"], first, second, row["model"], row["command"], row["outcome"]])
    return {"stable_fault_pairs": stable.summary(), "changed_fault_pairs": changed.summary()}


def retained_cases(framework, cases):
    lookup = {tuple(row["input"]): row for row in cases}
    count = 0
    for profile in PROFILES:
        for candidate, router in accepted(framework["profiles"][profile]["candidate_receipts"]).items():
            _, invert = project_wiring(candidate)
            for context in CONTEXTS:
                actuator, goal = context[2:]
                effect = context[actuator]
                model, _ = course(profile, candidate, context)
                expected = model, router[2 * model + goal], goal
                row = lookup[profile, effect, invert, goal, effect]
                check_replay((row["model"], row["command"], row["outcome"]), expected,
                             "all retained circuits refine the native noisy representative")
                count += 1
    return count


def collisions():
    possible = [{source_word(bit, fault, size=3) for fault in placements(3)} for bit in BITS]
    return [word for word in product(frame.SYMBOLS, repeat=3) if word in possible[0] & possible[1]]


def evidence(framework_path, native_path, noise_path, upstream):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    framework = load(framework_path, plan["framework_sha256"])
    native = load(native_path, plan["native_control_sha256"])
    noisy = load(noise_path, plan["noise_sha256"])
    classes = {profile: framework["summary"]["formed_seed_classes"][profile] for profile in PROFILES}
    check_replay(classes, dict.fromkeys(PROFILES, CAPACITY), "all formed seed classes")
    check_replay(classes, native["seed_classes"], "same native circuit scope")
    check_replay(noisy["source"]["baseline_sha256"], plan["framework_sha256"], "same noisy framework scope")
    routers, _ = retained_routers(framework)
    primitive, _, execution, macros = modules(upstream, plan["revision"], extra=("lafont_ic_macro_builder",))
    orders = POSITIONS, POSITIONS[::-1]
    words, decoded, witness = complete_frames(primitive, execution, macros, orders)
    literal, invalid = literal_controls(primitive.Net, macros, routers)
    diamond = diamonds(primitive.Net)
    shorter = collisions()
    check_replay(tuple(noisy["controls"]["short_frame"]["observation"]) in shorter, True, "original lower-bound witness")
    summary = {**words, **fault_pairs(decoded, literal), "primitive_diamonds": diamond}
    for name, row in summary.items():
        check_replay(row["cases"], plan[name], f"preregistered {name}")
    counts = {"online_orders_per_word": len(orders), "three_sample_collisions": len(shorter),
              "literal_control_cases": len(literal), "invalid_frame_controls": len(invalid),
              "retained_circuit_cases": retained_cases(framework, literal)}
    for name, count in counts.items():
        check_replay(count, plan[name], f"preregistered {name}")
    return {"study": "framework-native-noise", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "source": {key: plan[key] for key in ("revision", "framework_sha256", "native_control_sha256", "noise_sha256")},
            "seed_classes": classes, "coverage": summary, "counts": counts, "three_sample_collisions": shorter,
            "literal_controls": literal, "invalid_controls": invalid, "witness": witness}


def verify_native_noise(stored, framework_path, native_path, noise_path, upstream):
    expected = read_json(canonical_json(evidence(framework_path, native_path, noise_path, upstream)))
    check_replay(stored, expected, "primitive IC noisy observation evidence")
    grid = expected["coverage"]
    return grid["stable_fault_pairs"]["cases"] + grid["changed_fault_pairs"]["cases"]

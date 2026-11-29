"""Certify receipt semantics from bounded probes of an unlabelled selector."""

from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

from .attribution_calibration_study import SAFE, UNSAFE, classify, in_physical_order, learned_table, observation
from .attribution_coverage_study import CONTROLS, MOVES
from .attribution_latch_study import GOALS, RECEIPTS, VISIBLE, physical_paths, receipt_phases
from .attribution_memory_study import WORLDS, probe, score
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "attribution-blind-coverage.json"
CLEAN = ("", "a", "b", "a")
VARIED_CONTROL = 1


def prefixes(depth):
    for length in range(depth + 1):
        yield from product(MOVES, repeat=length)


def collect(bound, *, reset, move, sample):
    """The caller supplies only the three physical operations, with no selector label."""
    rows = {}
    for word in product(MOVES, repeat=bound - 1):
        reset()
        for depth in range(bound):
            if depth:
                move(word[depth - 1])
            prefix = word[:depth]
            if prefix not in rows:
                rows[prefix] = tuple(observation(before, after, (receipt,))
                                     for before, after, receipt in (sample(i) for i in range(len(CONTROLS))))
    return rows


def aggregate(rows):
    records = []
    for results in zip(*rows):
        phases = {phase for phase, _ in results}
        phase, = phases  # The same opaque batch has one fixed effect parity in every mode.
        support = {symbol for _, receipts in results for symbol in receipts}
        records.append((phase, tuple(symbol for symbol in RECEIPTS if symbol in support)))
    return tuple(records)


class Selector:
    def __init__(self, routing, outputs, world):
        self.routing = routing
        self.outputs = outputs
        self.mode = 0
        self.world = world

    def reset(self):
        self.mode = 0

    def move(self, command):
        self.mode = self.routing[self.mode][command]

    def sample(self, control):
        before = probe(self.world, 1)
        self.world = next(iter(physical_paths(self.world, CONTROLS[control])))
        return before, probe(self.world, 1), self.outputs[self.mode][control]


def learn(bound, routing, outputs, world):
    selector = Selector(routing, outputs, world)
    rows = collect(bound, reset=selector.reset, move=selector.move, sample=selector.sample)
    records = aggregate(rows.values())
    return classify(records), records, rows, selector.world


def reachable_modes(routing):
    modes = {0}
    while (extended := modes | {target for mode in modes for target in routing[mode]}) != modes:
        modes = extended
    return modes


def reference_records(outputs, modes):
    return tuple((count % 2, tuple(symbol for symbol in RECEIPTS if any(outputs[mode][i] == symbol for mode in modes)))
                 for i, count in enumerate(CONTROLS))


def classify_reference(records):
    channel = in_physical_order(CONTROLS, tuple(support for _, support in records))
    return SAFE if receipt_phases(channel) is not None else UNSAFE


def output_row(receipt, control=VARIED_CONTROL):
    return (*CLEAN[:control], receipt, *CLEAN[control + 1:])


def census(sizes, bound):
    digest, tally = EvidenceDigest(), Counter()
    for size in sizes:
        for routing in product(tuple(product(range(size), repeat=len(MOVES))), repeat=size):
            reachable = reachable_modes(routing)
            for varied in product(RECEIPTS, repeat=size):
                outputs = tuple(output_row(receipt) for receipt in varied)
                expected = reference_records(outputs, reachable)
                expected_verdict = classify_reference(expected)
                verdict, records, sampled, _ = learn(bound, routing, outputs, WORLDS[0])
                check_replay(records, expected, "opaque acquisition recovers exactly the reachable receipt sets")
                check_replay(verdict, expected_verdict, "black-box authorization agrees with global reachability")
                tally[size, verdict] += 1
                digest.record([routing, varied, sorted(reachable), verdict, records, list(sampled.items())])
    return {**digest.summary(), "by_size": [{"size": size, SAFE: tally[size, SAFE], UNSAFE: tally[size, UNSAFE]}
                                           for size in sizes]}


def isolating_routing(secret, *, absorbing_mismatch):
    terminal = len(secret)
    mismatch = terminal + 1 if absorbing_mismatch else 0
    chain = tuple(tuple(i + 1 if command == expected else mismatch for command in MOVES)
                  for i, expected in enumerate(secret))
    tail = (tuple(mismatch for _ in MOVES),)
    if absorbing_mismatch:
        tail += (tuple(mismatch for _ in MOVES),)
    return (*chain, *tail)


def endpoint(routing, word):
    mode = 0
    for command in word:
        mode = routing[mode][command]
    return mode


def verify_exact_word(routing, secret):
    """The independent language tracker remembers the literal prefix, or a mismatch."""
    pending, seen = [(0, ())], set()
    while pending:
        state = pending.pop()
        if state in seen:
            continue
        seen.add(state)
        mode, history = state
        check_replay(mode == len(secret), history == secret, "unbounded exact-word witness has no other fault word")
        for command in MOVES:
            extended = None if history is None else (*history, command)
            pending.append((routing[mode][command], extended if extended is not None and secret[:len(extended)] == extended
                            else None))


def lower_bounds(sizes):
    digest, rows = EvidenceDigest(), []
    for size in sizes:
        depth = size - 1
        words = tuple(prefixes(depth))
        uncapped_words = 0
        for secret in words:
            absorbing = len(secret) < depth
            routing = isolating_routing(secret, absorbing_mismatch=absorbing)
            check_replay(len(routing) <= size, True, "the alternative fits the advertised state bound")
            sample_sites = tuple(word for word in words if endpoint(routing, word) == len(secret))
            check_replay(sample_sites, (secret,), "only one word distinguishes the alternative within the depth cap")
            if absorbing:
                verify_exact_word(routing, secret)
                uncapped_words += 1
            for control, count in enumerate(CONTROLS):
                hazard = output_row("" if count % 2 else "a", control)
                outputs = tuple(hazard if mode == len(secret) else CLEAN for mode in range(len(routing)))
                check_replay(classify_reference(reference_records(outputs, reachable_modes(routing))), UNSAFE,
                             "even one missed control can hide a conflicting or silent-odd receipt")
                digest.record([size, secret, routing, control, hazard])
        rows.append({"size": size, "depth": depth, "capped_episodes": len(MOVES) ** depth,
                     "capped_receipt_rows": len(words), "uncapped_distinct_word_lower_bound": max(1, uncapped_words),
                     "uncapped_episodes_lower_bound": len(MOVES) ** (depth - 1) if depth else 1})
    return {**digest.summary(), "sizes": rows}


def deployment(routing, outputs, table, calibrated_world):
    pending = [(mode, calibrated_world, probe(calibrated_world, 1)) for mode in sorted(reachable_modes(routing))]
    seen, rows = set(), []
    while pending:
        state = pending.pop()
        if state in seen:
            continue
        seen.add(state)
        mode, world, memory = state
        check_replay(memory, probe(world, 1), "the learned bit preserves the total in the physical selector/body product")
        environment = probe(world, 0)
        for goal in GOALS:
            target = int(goal[-1])
            command = f"flip{target ^ environment}{target ^ memory}"
            check_replay(score("paired_action", world, goal, command)[1], True, "one fresh probe suffices after blind calibration")
            rows.append((mode, world, memory, goal, command))
        pending.extend((after, world, memory) for after in routing[mode])
        for control, count in enumerate(CONTROLS):
            receipt = outputs[mode][control]
            after = table[len(VISIBLE) * memory + VISIBLE.index(receipt)] if receipt else memory
            pending.extend((mode, body, after) for body in physical_paths(world, count))
    return rows


def fixtures():
    routing = ((1, 0), (2, 1), (2, 0))
    clean = (("", "b", "", "b"), ("", "b", "", "b"), ("a", "b", "", "b"))
    cases = {}
    for name, outputs, expected in (
        ("learned_inverted_polarity", clean, SAFE),
        ("hidden_silence", (CLEAN, CLEAN, output_row("")), UNSAFE),
        ("hidden_shared_receipt", (CLEAN, CLEAN, output_row("b")), UNSAFE),
    ):
        runs = []
        for world in WORLDS:
            verdict, records, measured, after = learn(3, routing, outputs, world)
            check_replay(verdict, expected, "physical blind controls")
            table = learned_table(records) if verdict == SAFE else None
            run = {"old": world, "rows": list(measured.items()), "table": table, "calibration_end": after}
            if table is not None:
                run["deployment"] = deployment(routing, outputs, table, after)
                check_replay(table, (0, 1, 1, 0), "opaque calibration learned the swapped receipt polarity")
            else:
                truncated, _, observed, _ = learn(2, routing, outputs, world)
                check_replay(truncated, SAFE, "a false bound can make clean observed rows look complete")
                check_replay(set(observed.values()), {measured[()]}, "matching observable rows can conceal different routing")
                run["false_bound_rows"] = list(observed.items())
            runs.append(run)
        cases[name] = {"routing": routing, "outputs": outputs, "decision": expected, "runs": runs}
    return cases


def quotient_control():
    routing = ((1, 2), (0, 3), (4, 1), (2, 0), (3, 1))
    classes = (0, 0, 1, 1, 1)
    quotient = ((0, 1), (1, 0))
    class_outputs = (CLEAN, output_row("b", control=0))
    outputs = tuple(class_outputs[index] for index in classes)
    for mode, row in enumerate(routing):
        check_replay(tuple(classes[after] for after in row), quotient[classes[mode]],
                     "the two behavior classes are closed under both moves")
    check_replay(reachable_modes(routing), set(range(len(routing))), "all five physical modes are reachable")
    observations = []
    for world in WORLDS:
        verdict, records, rows, after = learn(len(quotient), routing, outputs, world)
        check_replay(verdict, SAFE, "a bound on behavior classes is sufficient")
        check_replay(records, reference_records(outputs, reachable_modes(routing)), "the smaller bound still covers every receipt")
        observations.append({"old": world, "rows": list(rows.items()),
                             "deployment": deployment(routing, outputs, learned_table(records), after)})
    return {"routing": routing, "outputs": outputs, "classes": classes, "quotient": quotient, "runs": observations}


def evidence(coverage_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(coverage_path, plan["attribution_coverage_sha256"])
    check_replay(source["study"], "attribution-coverage", "pinned labelled-selector baseline")
    results = census(plan["selector_sizes"], plan["max_census_bound"])
    check_replay(results["cases"], sum(size ** (len(MOVES) * size) * len(RECEIPTS) ** size for size in plan["selector_sizes"]),
                 "all preregistered transition and receipt combinations")
    return {"study": "attribution-blind-coverage", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "census": results, "lower_bounds": lower_bounds(plan["lower_bound_sizes"]), "fixtures": fixtures(),
            "quotient_control": quotient_control()}


def verify_attribution_blind_coverage(stored, coverage_path):
    expected = read_json(canonical_json(evidence(coverage_path)))
    check_replay(stored, expected, "coverage with hidden selector identities")
    return expected["census"]["cases"]

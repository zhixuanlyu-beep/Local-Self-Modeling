"""Distinguish possible, feedback-guaranteed, and blind-guaranteed selector coverage."""

from collections import Counter, deque
from functools import lru_cache
from hashlib import sha256
from itertools import count, product
from pathlib import Path

from .attribution_blind_coverage_study import CLEAN, Selector, aggregate, deployment, output_row, reference_records
from .attribution_calibration_study import SAFE, UNSAFE, classify, learned_table
from .attribution_coverage_study import MOVES
from .attribution_live_coverage_study import reachable, survey
from .attribution_memory_study import WORLDS
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "attribution-uncertain-coverage.json"
POSSIBLE_ONLY = (7,) * 6
FEEDBACK_ONLY = (4, 3, 3, 4, 1, 2)
BLIND_CONTROL = (3, 2, 4, 6, 1, 1)


def modes_of(mask):
    return tuple(index for index in range(mask.bit_length()) if mask & (1 << index))


def size_of(routing):
    return len(routing) // len(MOVES)


def avoidance_rows(routing, target):
    """Delete visits to the target and renumber the remaining states."""
    lower = (1 << target) - 1
    return tuple((mask & lower) | ((mask >> 1) & ~lower)
                 for i, mask in enumerate(routing) if i // len(MOVES) != target)


def after_move(routing, subset, command):
    after = 0
    while subset:
        bit = subset & -subset
        after |= routing[len(MOVES) * (bit.bit_length() - 1) + command]
        subset ^= bit
    return after


def sight_ranks(avoidance):
    size = size_of(avoidance)
    ranks, reached = [None] * size, 0
    for depth in range(1, size + 1):
        to_add = [mode for mode in range(size) if ranks[mode] is None
                  and any(not (avoidance[len(MOVES) * mode + command] & ~reached) for command in MOVES)]
        for mode in to_add:
            ranks[mode] = depth
            reached |= 1 << mode
    return tuple(ranks)


def blind_word(avoidance):
    root = (1 << size_of(avoidance)) - 1
    pending, seen = deque([(root, ())]), {root}
    while pending:
        subset, word = pending.popleft()
        if subset == 0:
            return word
        for command in MOVES:
            after = after_move(avoidance, subset, command)
            if after not in seen:
                seen.add(after)
                pending.append((after, (*word, command)))
    return None


def literal_after(rows, modes, command):
    return {target for mode in modes for target in rows[mode][command]}


def literal_rows(routing):
    return tuple(tuple(modes_of(routing[len(MOVES) * mode + command]) for command in MOVES)
                 for mode in range(size_of(routing)))


def literal_survivors(rows, word):
    modes = set(range(len(rows)))
    for command in word:
        modes = literal_after(rows, modes, command)
    return modes


@lru_cache(maxsize=None)
def target_certificate(avoidance):
    rows = literal_rows(avoidance)
    size = len(rows)
    word = blind_word(avoidance)
    ranks = sight_ranks(avoidance)
    expected_word = next((probe_word for length in range(1 << size)
                          for probe_word in product(MOVES, repeat=length) if not literal_survivors(rows, probe_word)), None)
    check_replay(word, expected_word, "subset search agrees with exhaustive bounded words")
    best = [None] * size
    for policy in product(MOVES, repeat=size):
        for mode in range(size):
            modes = {mode}
            for depth in range(1, size + 1):
                modes = {target for current in modes for target in rows[current][policy[current]]}
                if not modes:
                    best[mode] = depth if best[mode] is None else min(best[mode], depth)
                    break
    check_replay(ranks, tuple(best), "feedback ranks agree with exhaustive stationary mode policies")
    return word, ranks


def union_edges(rows):
    return tuple(tuple(sorted(set().union(*row))) for row in rows)


def classify_routing(routing):
    size = size_of(routing)
    rows = literal_rows(routing)
    physical = union_edges(rows)
    connected = all(len(reachable(physical, mode)) == size for mode in range(size))
    certificates = []
    for target in range(size):
        remaining = tuple(mode for mode in range(size) if mode != target)
        literal = tuple(tuple(tuple(remaining.index(after) for after in outcomes if after in remaining)
                              for outcomes in rows[mode]) for mode in remaining)
        avoidance = avoidance_rows(routing, target)
        check_replay(literal_rows(avoidance), literal, "mask projection preserves each physical non-target transition")
        certificates.append(target_certificate(avoidance))
    visible = all(None not in ranks for _, ranks in certificates)
    blind = all(word is not None for word, _ in certificates)
    check_replay(blind <= visible <= connected, True, "the three guarantees are nested")
    return connected, visible, blind, tuple(certificates)


def routing_census(sizes):
    grid, counts, eligible = EvidenceDigest(), [], {}
    for size in sizes:
        tally, eligible[size] = Counter(), []
        for routing in product(range(1, 1 << size), repeat=len(MOVES) * size):
            connected, visible, blind, certificates = classify_routing(routing)
            tally["tables"] += 1
            tally["possible"] += connected
            tally["visible"] += visible
            tally["blind"] += blind
            if blind:
                eligible[size].append(routing)
                tally["deterministic"] += all(mask.bit_count() == 1 for mask in routing)
            grid.record([routing, connected, visible, blind, certificates])
        counts.append({"size": size, **tally})
    return {**grid.summary(), "by_size": counts}, eligible


def misses(avoidance, word):
    modes = (1 << size_of(avoidance)) - 1
    for command in word:
        modes = after_move(avoidance, modes, command)
        if not modes:
            return False
    return bool(modes)


def common_word(automata):
    blockers = {}
    for depth in count():
        for word in product(MOVES, repeat=depth):
            if any(misses(blocker, word) for blocker in blockers):
                continue
            blocker = next((avoidance for avoidance in automata if misses(avoidance, word)), None)
            if blocker is None:
                return word, tuple(blockers)
            blockers[blocker] = None


def literal_coverage(rows, word):
    states = {(mode, frozenset({mode})) for mode in range(len(rows))}
    for command in word:
        states = {(after, seen | {after}) for mode, seen in states for after in rows[mode][command]}
    return all(len(seen) == len(rows) for _, seen in states)


def compile_family_words(eligible, sizes):
    automata, routings, results = {}, [], []
    for size in sizes:
        routings.extend(eligible[size])
        for routing in eligible[size]:
            for target in range(size):
                automata.setdefault(avoidance_rows(routing, target), (routing, target))
        word, blockers = common_word(automata)
        digest, exclusions = EvidenceDigest(), EvidenceDigest()
        for routing in routings:
            check_replay(literal_coverage(literal_rows(routing), word), True,
                         "every adversarial path of each eligible routing visits all modes")
            digest.record(routing)
        for length in range(len(word)):
            for shorter in product(MOVES, repeat=length):
                index = next((i for i, auto in enumerate(blockers) if literal_survivors(literal_rows(auto), shorter)), None)
                check_replay(index is not None, True, "each shorter word has a surviving path avoiding a genuine target")
                exclusions.record([shorter, index])
        results.append({"bound": size, "word": word, "automata": len(automata), "eligible_replays": digest.summary(),
                        "excluded_words": exclusions.summary(), "blockers": [automata[auto] for auto in blockers]})
    return results


def survey_path(routing, outputs, word, path, old):
    selector = Selector(routing, outputs, old)
    selector.mode = path[0]
    planned = iter(path[1:])

    def move(command):
        target = next(planned)
        check_replay(target in routing[selector.mode][command], True, "the selected trace uses an allowed physical outcome")
        selector.mode = target

    rows = survey(word, move=move, sample=selector.sample)
    return aggregate(rows), rows, selector.world


def physical_control(word):
    routing = literal_rows(BLIND_CONTROL)
    paths = [(mode,) for mode in range(len(routing))]
    for command in word:
        paths = [(*path, target) for path in paths for target in routing[path[-1]][command]]
    normal = (("", "b", "a", "b"),) * len(routing)
    unsafe = (CLEAN, output_row(""), CLEAN)
    digest, physical_runs = EvidenceDigest(), 0
    example_table = None
    for outputs, expected in ((normal, SAFE), (unsafe, UNSAFE)):
        for path, old in product(paths, WORLDS):
            records, rows, terminal = survey_path(routing, outputs, word, path, old)
            check_replay(records, reference_records(outputs, range(len(routing))), "every literal path yields the same full supports")
            check_replay(classify(records), expected, "the learned gate handles arbitrary realized selector outcomes")
            actions = ()
            if expected == SAFE:
                example_table = learned_table(records)
                actions = deployment(union_edges(routing), outputs, example_table, terminal)
                physical_runs += len(actions)
            digest.record([expected, path, old, rows, actions])
    return {**digest.summary(), "routing": BLIND_CONTROL, "paths": len(paths), "learned_update": example_table,
            "deployed_actions": physical_runs}


def losing_controls():
    weak = classify_routing(POSSIBLE_ONLY)
    visible = classify_routing(FEEDBACK_ONLY)
    check_replay(weak[:3], (True, False, False), "arbitrary outcomes can defeat visible control despite possible paths")
    check_replay(visible[:3], (True, True, False), "mode feedback can guarantee coverage where blind control fails")
    routing = literal_rows(FEEDBACK_ONLY)
    pair = {0, 1}
    for command in MOVES:
        check_replay(literal_after(routing, pair, command) - {2}, pair, "the full avoiding subset is stable under both commands")
    safe, poisoned = (CLEAN,) * 3, (CLEAN, CLEAN, output_row(""))
    check_replay(classify(reference_records(poisoned, range(3))), UNSAFE, "the never-seen receipt would make deployment unsafe")
    digest = EvidenceDigest()
    for word in product(MOVES, repeat=6):
        # With these rows, choosing the source opposite the next command stays in the avoiding pair.
        path = tuple(1 - command for command in word) + (0,)
        for old in WORLDS:
            normal = survey_path(routing, safe, word, path, old)
            check_replay(survey_path(routing, poisoned, word, path, old), normal,
                         "the omitted hazard can reproduce every measurement on an avoiding path")
            digest.record([word, path, old, normal])
    return {"possible_only": POSSIBLE_ONLY, "feedback_only": FEEDBACK_ONLY, "blind_trap_target": 2,
            "trap_survivors": sorted(pair), "feedback_target_ranks": visible[3][2][1], "replay": digest.summary()}


def evidence(live_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(live_path, plan["attribution_live_coverage_sha256"])
    check_replay(source["study"], "attribution-live-coverage", "pinned deterministic coverage baseline")
    sizes = plan["selector_sizes"]
    census, eligible = routing_census(sizes)
    check_replay(census["cases"], sum(((1 << size) - 1) ** (len(MOVES) * size) for size in sizes),
                 "every nonempty successor table is represented")
    check_replay([row["deterministic"] for row in census["by_size"]],
                 [row["new_routings"] for row in source["shortest_words"][:len(sizes)]],
                 "the deterministic subfamily recovers the previous strong-connectivity census")
    words = compile_family_words(eligible, sizes)
    return {"study": "attribution-uncertain-coverage", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "census": census, "compiled_words": words, "physical_control": physical_control(words[-1]["word"]),
            "losing_controls": losing_controls()}


def verify_attribution_uncertain_coverage(stored, live_path):
    expected = read_json(canonical_json(evidence(live_path)))
    check_replay(stored, expected, "selector coverage against arbitrary outcomes")
    return expected["census"]["cases"]

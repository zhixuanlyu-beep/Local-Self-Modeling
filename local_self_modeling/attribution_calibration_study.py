"""Learn receipt semantics from measured effects under an explicit coverage contract."""

from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

from .attribution_latch_study import (
    ALLOWED, BATCH_SIZES, RECEIPTS, VISIBLE, physical_paths, receipt_phases, replay, transitions,
)
from .attribution_memory_study import BITS, WORLDS, probe
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "attribution-calibration.json"
CONTROLS = tuple(range(4))
BLOCK_SIZE = 3
SELECTIONS = tuple(product(BITS, repeat=len(CONTROLS)))
SAFE, UNSAFE, UNKNOWN = "safe", "unsafe", "unknown"


def observation(before, after, word):
    return before ^ after, tuple(symbol for symbol in RECEIPTS if symbol in word)


def classify(records):
    even, odd = set(), set()
    for phase, support in (record for record in records if record is not None):
        (odd if phase else even).update(support)
    if "" in odd or even & odd or even.issuperset(VISIBLE):
        return UNSAFE
    if None in records:
        return UNKNOWN
    return SAFE


def learned_table(records):
    check_replay(classify(records), SAFE, "deployment requires a safe completed calibration")
    odd = {symbol for phase, support in records if phase for symbol in support}
    return tuple(memory ^ (symbol in odd) for memory in BITS for symbol in VISIBLE)


def block_paths(old, count):
    paths = [(old, ())]
    for _ in range(BLOCK_SIZE):
        paths = [(trace[-1], (*history, trace)) for world, history in paths
                 for trace in physical_paths(world, count).values()]
    return paths


def covered_blocks():
    digest, samples = EvidenceDigest(), {}
    for count, old in product(BATCH_SIZES, WORLDS):
        paths = block_paths(old, count)
        for word in product(RECEIPTS, repeat=BLOCK_SIZE):
            observations = {observation(probe(old, 1), probe(after, 1), word) for after, _ in paths}
            support = tuple(sorted(set(word)))
            check_replay(observations, {(count % 2, support)}, "endpoint measurements recover the phase and support")
            for offset in range(BLOCK_SIZE):
                check_replay(set((word * 2)[offset:offset + BLOCK_SIZE]), set(support),
                             "the sampled word extends to a covered schedule")
            digest.record([count, old, word, paths])
            after, history = paths[0]
            samples.setdefault((count, old, support), (after, word, history))
    return samples, digest.summary()


def actual_routings():
    for odd_controls in combinations(CONTROLS, 2):
        even, odd = iter((0, 2)), iter((1, 3))
        yield tuple(next(odd if control in odd_controls else even) for control in CONTROLS)


def calibration_run(routing, supports, old, samples):
    records, steps = [], []
    for count, support in zip(routing, supports):
        after, word, history = samples[count, old, support]
        before_reading, after_reading = probe(old, 1), probe(after, 1)
        records.append(observation(before_reading, after_reading, word))
        steps.append({"before_reading": before_reading, "after_reading": after_reading, "batches": history, "word": word})
        old = after
    return tuple(records), steps, old


def in_physical_order(routing, supports):
    return tuple(supports[routing.index(count)] for count in BATCH_SIZES)


def widened(supports, control, hazard):
    return tuple(tuple(sorted(set(support) | {hazard})) if i == control else support
                 for i, support in enumerate(supports))


def unbounded_alternatives(routing, supports):
    for control in CONTROLS:
        if routing[control] % 2:
            alternative = widened(supports, control, "")
            check_replay(receipt_phases(in_physical_order(routing, alternative)), None, "silent odd alternative is unsafe")
            check_replay(all(set(old).issubset(new) for old, new in zip(supports, alternative)), True,
                         "every sequence allowed by the safe channel is also allowed by the unsafe channel")
            yield alternative


def covered_lower_bound():
    routing = BATCH_SIZES
    clean = (("",), ("a",), ("",), ("a",))
    alternatives = []
    for control, (count, (benign,)) in enumerate(zip(routing, clean)):
        hazard = "" if count % 2 else "a"
        poisoned = widened(clean, control, hazard)
        schedule = (benign, benign, hazard) * 2
        for offset in range(BLOCK_SIZE):
            check_replay(set(schedule[offset:offset + BLOCK_SIZE]), set(poisoned[control]),
                         "periodic alternative obeys every three-request window")
        check_replay(receipt_phases(poisoned), None, "the unseen third result changes the deployment decision")
        alternatives.append({"control": control, "support": poisoned, "cycle": schedule[:BLOCK_SIZE]})
    checked = 0
    for counts in product(range(BLOCK_SIZE + 1), repeat=len(CONTROLS)):
        if all(count == BLOCK_SIZE for count in counts):
            continue
        alternative = next(row for row in alternatives if counts[row["control"]] < BLOCK_SIZE)
        control = alternative["control"]
        pulls = counts[control]
        check_replay(alternative["cycle"][:pulls], clean[control] * pulls,
                     "each incomplete capped pull vector has an indistinguishable unsafe channel")
        checked += 1
    return {"worst_case_requests": BLOCK_SIZE * len(CONTROLS), "partial_pull_vectors": checked,
            "safe_support": clean, "alternatives": alternatives}


def census(samples):
    grid, partial, alternatives = EvidenceDigest(), EvidenceDigest(), EvidenceDigest()
    completion_flags, profiles, action_rows, examples = {}, Counter(), 0, {}
    for routing in actual_routings():
        for supports in product(ALLOWED, repeat=len(CONTROLS)):
            channel = in_physical_order(routing, supports)
            known = receipt_phases(channel)
            expected = SAFE if known is not None else UNSAFE
            records = tuple((count % 2, support) for count, support in zip(routing, supports))
            for old in WORLDS:
                measured, steps, after = calibration_run(routing, supports, old, samples)
                check_replay(measured, records, "the learner only receives reconstructed records")
                check_replay(classify(measured), expected, "calibration agrees with the known-channel test")
            row = {"routing": routing, "supports": supports, "conclusion": expected}
            if expected == SAFE:
                table = learned_table(measured)
                actions = replay(transitions(channel), table)
                for action in actions:
                    check_replay(action["memory"], probe(action["world"], 1), "learned latch retains the current total")
                first_actions = [action for action in actions if action["old"] == after and not action["history"]]
                check_replay({action["memory"] for action in first_actions}, {steps[-1]["after_reading"]},
                             "the last calibration probe initializes deployment without an extra probe")
                action_rows += len(actions)
                row["table"] = table
                for alternative in unbounded_alternatives(routing, supports):
                    alternatives.record([routing, supports, alternative])
            if expected not in examples:
                examples[expected] = {**row, "steps": steps, "calibration_end": after}
            grid.record(row)
            profiles[expected] += 1
            for selection in SELECTIONS:
                observed = tuple(record if use else None for record, use in zip(records, selection))
                completion_flags[observed] = completion_flags.get(observed, 0) | (1 if expected == SAFE else 2)
    counts = {count: Counter() for count in range(len(CONTROLS) + 1)}
    labels = {1: SAFE, 2: UNSAFE, 3: UNKNOWN}
    for observed, flags in completion_flags.items():
        decision = classify(observed)
        check_replay(decision, labels[flags], "partial classifier agrees with all compatible completions")
        counts[len(CONTROLS) - observed.count(None)][decision] += 1
        partial.record([observed, decision, flags])
    return {"profiles": {**grid.summary(), "counts": dict(profiles), "deployment_replays": action_rows},
            "partial": {**partial.summary(), "by_completed_blocks": [dict(counts[k]) for k in counts]},
            "unrestricted_alternatives": alternatives.summary(), "examples": examples}


def evidence(latch_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(latch_path, plan["attribution_latch_sha256"])
    check_replay(source["study"], "attribution-latch", "pinned study with known receipt semantics")
    check_replay(len(CONTROLS), plan["opaque_controls"], "preregistered control count")
    check_replay(BLOCK_SIZE, plan["pulls_per_block"], "preregistered covering window")
    samples, blocks = covered_blocks()
    results = census(samples)
    check_replay(results["profiles"]["cases"], plan["channels_per_assignment"] * plan["parity_assignments"],
                 "complete hidden parity and support census")
    known_safe = sum(channels for tables, channels in source["census"]["tables_per_channel_histogram"] if tables)
    check_replay(results["profiles"]["counts"][SAFE], known_safe * plan["parity_assignments"],
                 "calibration recovers every feasible profile from the known-channel baseline")
    return {"study": "attribution-calibration", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "covered_blocks": blocks, "minimax": covered_lower_bound(), **results}


def verify_attribution_calibration(stored, latch_path):
    expected = read_json(canonical_json(evidence(latch_path)))
    check_replay(stored, expected, "calibrated receipt semantics and indistinguishability witnesses")
    return expected["profiles"]["cases"]

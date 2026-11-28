"""Independent oracle and coverage of version-free physical guards."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path

from .evidence import check_replay
from .framework import BITS, CAPACITY, CONTEXTS, SLOTS, BodyEpisode, assemble
from .framework_drift import ACT, MAX_ATTEMPTS, SEAL, Revision
from .framework_drift_study import WORLDS, load, toggle
from .framework_local_check import LocalBody, control
from .framework_noise import ACQUISITION_SIZE, FRAME_SIZE, Faults
from .framework_noise_study import EvidenceDigest, placements, reference_word
from .framework_reference import ports
from .framework_study import accepted
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "framework-local-check.json"
NO_FAULT = Faults()


def schedules(initial, last=ACT):
    yield ()
    for first in WORLDS:
        if first == initial:
            continue
        for first_slot in range(last + 1):
            revision = Revision(0, first_slot, first)
            yield (revision,)
            for second in WORLDS:
                if second == first:
                    continue
                for slot in range(first_slot, last + 1):
                    yield revision, Revision(0, slot, second)
                for slot in range(last + 1):
                    yield revision, Revision(1, slot, second)


def stressed(context):
    initial, actuator = context[:2], context[2]
    changed = toggle(initial, actuator)
    return (
        (Revision(0, ACT, changed), Revision(1, ACT, initial)),
        (Revision(0, 4 * actuator + 1, changed), Revision(0, 4 * actuator + 3, initial)),
    )


def reference_preparation(profile, context, candidate, router, fault, body_at, *, override):
    actuator, goal = context[2:]
    socket, sources, table = ports(candidate)
    recovered = []
    for phase in BITS:
        word = []
        for slot in range(FRAME_SIZE):
            position = phase * FRAME_SIZE + slot
            body = body_at(position)
            raw = (body[phase] if profile == "standard" else 0, 1, phase,
                   1 - body[phase] if profile == "repaired" else 0)[socket]
            word.append(None if position == fault.erase else
                        (1 - raw if position == fault.flip else raw))
        candidates = [
            bit for bit in BITS if sum(raw is not None and raw != bit for raw in word) <= 1
        ]
        if len(candidates) != 1:
            return {"samples": FRAME_SIZE * (phase + 1), "failure": "ambiguous_measurement"}
        recovered.append(candidates[0])
    memory = (0, 0)
    for bit in recovered:
        inputs = (0, bit, *memory)
        memory = inputs[sources[0]], inputs[sources[1]]
    body_at(SEAL)
    signal = (table >> (4 * memory[0] + 2 * memory[1] + actuator) & 1) ^ override
    return {"samples": ACQUISITION_SIZE, "signal": signal,
            "predicted_effect": router[2 * signal], "command": router[2 * signal + goal]}


def exact(profile, context, candidate, router, script, fault, *, override=False):
    body = context[:2]
    actuator = context[2]
    by_slot = defaultdict(list)
    for event in script:
        by_slot[event.attempt, event.boundary].append(event.body)
    revisions = 0

    def advance(attempt, boundary):
        nonlocal body, revisions
        updates = by_slot[attempt, boundary]
        if updates:
            body = updates[-1]
            revisions += len(updates)
        return body

    history = []
    for attempt in range(MAX_ATTEMPTS):
        row = reference_preparation(profile, context, candidate, router, fault,
                                    lambda boundary: advance(attempt, boundary), override=override)
        history.append(row)
        if "failure" in row:
            continue
        advance(attempt, ACT)
        mismatch = row["predicted_effect"] != body[actuator]
        row["failure"] = "effect_changed" if mismatch else None
        if not mismatch:
            return {"status": "fired", "outcome": int(body[actuator] != row["command"]),
                    "history": history, "revisions": revisions}
    return {"status": "exhausted", "outcome": None, "history": history, "revisions": revisions}


def guard_matrix(*, execute):
    out = EvidenceDigest()
    for effect, prediction, command, (flip, erase) in product(BITS, BITS, BITS, placements(FRAME_SIZE)):
        result = int(effect != command) if effect == prediction else None
        if execute:
            body = LocalBody("standard", (effect, 0), 0)
            actual = body.guarded_act(prediction, command, Faults(flip, erase))
            check_replay(actual, result, "protected local guard outcome")
            check_replay(body.fired, result is not None, "guard never bypasses a mismatch")
        out.record([effect, prediction, command, flip, erase,
                    reference_word([effect] * FRAME_SIZE, flip, erase), result])
    return out.summary()


def matrix(baseline, plan, *, execute):
    reliable, stress, interventions = EvidenceDigest(), EvidenceDigest(), EvidenceDigest()
    acquisition_faults = [Faults(*positions) for positions in placements(ACQUISITION_SIZE)]
    guard_faults = [Faults(*positions) for positions in placements(FRAME_SIZE)]
    counters = Counter()
    for profile in ("standard", "repaired"):
        for candidate, router in accepted(baseline["profiles"][profile]["candidate_receipts"]).items():
            wiring = assemble(candidate, SLOTS)
            for context in CONTEXTS:
                goal = context[3]

                def compare(events, fault, guard_fault, override=False):
                    expected = exact(profile, context, candidate, router, events, fault, override=override)
                    if execute:
                        actual = control(profile, context, wiring, router, events, fault, guard_fault,
                                         override=override)
                        check_replay(actual, expected, f"{profile}/{candidate}/{context} local proof")
                    check_replay(expected["status"], "exhausted" if override else "fired", "bounded progress")
                    check_replay(expected["outcome"], None if override else goal, "physical outcome")
                    if not override and len(expected["history"]) - 1 > expected["revisions"]:
                        raise ValueError("a canceled attempt failed to charge an actual change")
                    return expected

                count = 0
                for events in schedules(context[:2]):
                    actual = compare(events, NO_FAULT, NO_FAULT)
                    reliable.record([profile, candidate, context,
                                     [[r.attempt, r.boundary, r.body] for r in events], actual])
                    counters[f"attempts:{len(actual['history'])}"] += 1
                    if actual["revisions"] and len(actual["history"]) == 1:
                        counters["changed_but_no_restart"] += 1
                    count += 1
                check_replay(count, plan["reliable_histories_per_context"], "schedule cases per context")
                for index, fault in enumerate(acquisition_faults):
                    guard_fault = guard_faults[index % len(guard_faults)]
                    label = [profile, candidate, context, fault.flip, fault.erase, guard_fault.flip, guard_fault.erase]
                    for case, events in enumerate(stressed(context)):
                        stress.record([label, case, compare(events, fault, guard_fault)])
                    interventions.record([label, compare((), fault, guard_fault),
                                          compare((), fault, guard_fault, override=True)])
    return {
        "reliable_cases": {**reliable.summary(), "outcomes": dict(counters)},
        "noisy_stress_cases": stress.summary(), "stable_intervention_pairs": interventions.summary(),
    }


def separated_counterexample(*, execute):
    before = BodyEpisode("standard", (0, 0, 0, 0))
    after = BodyEpisode("standard", (1, 0, 0, 0))
    recorded = {"predicted_effect": 0, "command": 0, "target": 0, "observed_before_change": 0,
                "outcome_after_unprotected_change": 1}
    if execute:
        check_replay(before._apply(0, 0), recorded["observed_before_change"], "unchecked probe")
        check_replay(after._apply(0, recorded["command"]), recorded["outcome_after_unprotected_change"],
                     "race between verification and execution")
    return recorded


def evidence(framework_path, drift_path, *, execute):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    baseline = load(framework_path, plan["framework_sha256"])
    drift = load(drift_path, plan["drift_sha256"])
    coverage = {profile: baseline["summary"]["formed_seed_classes"][profile]
                for profile in ("standard", "repaired")}
    check_replay(coverage, {"standard": CAPACITY, "repaired": CAPACITY}, "positive seed classes")
    check_replay(drift["seed_classes"], coverage, "baseline drift scope")
    grids = matrix(baseline, plan, execute=execute)
    grids["guard_cases"] = guard_matrix(execute=execute)
    for name, row in grids.items():
        check_replay(row["cases"], plan[name], f"preregistered {name}")
    return {"study": "framework-local-check", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "source": {key: plan[key] for key in ("framework_sha256", "drift_sha256")}, "seed_classes": coverage,
            "grid": grids, "non_atomic_counterexample": separated_counterexample(execute=execute)}


def verify_local_check(stored, framework_path, drift_path):
    expected = read_json(canonical_json(evidence(framework_path, drift_path, execute=False)))
    check_replay(stored, expected, "version-free check evidence")
    return expected["grid"]["reliable_cases"]["cases"]

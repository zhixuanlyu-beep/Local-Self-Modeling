"""Replay local progress with complete fault pairs and a periodic obstruction."""

from hashlib import sha256
from itertools import islice, product
from pathlib import Path

from .evidence import check_replay
from .framework import BITS, CAPACITY, CONTEXTS, SLOTS, assemble
from .framework_drift import MAX_ATTEMPTS, Revision
from .framework_drift_study import load, toggle
from .framework_local_progress import COMMIT, CONFIRM, FIRST_PROBE, attempts, projected_signal
from .framework_noise import FRAME_SIZE, Faults
from .framework_noise_study import EvidenceDigest, placements
from .framework_permit import PermitBody, control as legacy_control
from .framework_reference import course
from .framework_study import accepted
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "framework-local-progress.json"
FAULTS = tuple(Faults(*pair) for pair in placements(FRAME_SIZE))
FULL = list(range(COMMIT + 1))


def real_run(profile, context, wiring, router, faults, limit, *, churn=False, late_flips=0, aba=None):
    world = context[:2]
    actuator, target = context[2:]
    body = PermitBody(profile, world, actuator)
    boundaries = []

    def advance(index, boundary):
        nonlocal world
        if index == len(boundaries):
            boundaries.append([])
        boundaries[index].append(boundary)
        if churn:
            world = toggle(world, 1 - actuator)
            body.revise(world)
        if boundary == COMMIT and (late_flips is None or index < late_flips):
            world = toggle(world, actuator)
            body.revise(world)
        if index == 0 and boundary == aba:
            body.revise(toggle(world, actuator))
            body.revise(world)

    result = list(islice(attempts(body, wiring, router, target, advance, faults), limit))
    check_replay(body.fired, any(step["outcome"] is not None for step in result), "one committed action")
    return result, boundaries, world


def projection(profile, candidate, context, wiring, router, out, *, execute):
    actuator, target = context[2:]
    effect = context[actuator]
    original, _ = course(profile, candidate, context)
    completions = set()
    for other in BITS:
        equivalent = list(context)
        equivalent[1 - actuator] = other
        signal, pulses = course(profile, candidate, equivalent)
        check_replay(signal, original, "unchanged prediction under unselected completion")
        check_replay(router[2 * signal:2 * signal + 2], [effect, 1 - effect], "effect and command map")
        raw = pulses[actuator]["sample"]
        check_replay(raw, effect ^ (profile == "repaired"), "retained sensor of selected effect")
        completions.add(pulses[1 - actuator]["sample"])
        out.record([profile, candidate, context, other, pulses, signal, router[2 * signal + target]])
    check_replay(sorted(completions), [0, 1], "zero filler corresponds to a real completion")
    if execute:
        check_replay(projected_signal(wiring, actuator, raw), original, "projected runtime signal")
    return original


def proposal(signal, router, target, *, failure=None, probes=FRAME_SIZE):
    return {"signal": signal, "predicted_effect": router[2 * signal], "command": router[2 * signal + target],
            "failure": failure, "probes": probes, "outcome": target if failure is None else None}


def legacy_obstruction(profile, context, wiring, router, *, execute):
    world, actuator = context[:2], context[2]
    revisions = []
    for index in range(MAX_ATTEMPTS):
        for slot in range(1, FRAME_SIZE):
            world = toggle(world, 1 - actuator)
            revisions.append(Revision(index, FRAME_SIZE * (1 - actuator) + slot, world))
    expected = {"status": "exhausted", "outcome": None, "revisions": len(revisions),
                "history": [{"failure": "ambiguous_measurement", "samples": FRAME_SIZE * (2 - actuator)}]
                * MAX_ATTEMPTS}
    if execute:
        check_replay(legacy_control(profile, context, wiring, router, revisions, Faults(), Faults()),
                     expected, "old full-body sampler fails on unrelated writes")
    return [[event.attempt, event.boundary, event.body] for event in revisions], expected


def matrix(baseline, plan, *, execute):
    coverage = {name: EvidenceDigest() for name in (
        "projection_cases", "irrelevant_churn_cases", "prefix_recovery_cases", "aba_revocation_cases",
        "late_flip_cycle_cases", "legacy_churn_cases",
    )}
    examples = {}
    count = plan["failed_attempts_in_recovery"]
    for profile in ("standard", "repaired"):
        for candidate, router in accepted(baseline["profiles"][profile]["candidate_receipts"]).items():
            wiring = assemble(candidate, SLOTS)
            for context in CONTEXTS:
                key = [profile, candidate, context]
                world, (actuator, target) = context[:2], context[2:]
                signal = projection(profile, candidate, context, wiring, router, coverage["projection_cases"],
                                    execute=execute)
                other_world = toggle(world, actuator)
                other_signal, _ = course(profile, candidate, (*other_world, actuator, target))
                check_replay(other_signal, 1 - signal, "the selected effect changes the model signal")
                signals = (signal, other_signal)
                complete = proposal(signal, router, target)
                revoked = tuple(proposal(s, router, target, failure="commit_revoked") for s in signals)

                for acq, probe in product(FAULTS, repeat=2):
                    expected = [complete], [FULL], world
                    if execute:
                        actual = real_run(profile, context, wiring, router, lambda _: (acq, probe), 2, churn=True)
                        check_replay(actual, expected, "unrelated revision at every operation")
                    coverage["irrelevant_churn_cases"].record([key, acq.flip, acq.erase, probe.flip, probe.erase, expected])

                for offset in range(len(FAULTS)):
                    def pair(index):
                        return FAULTS[(offset + index) % len(FAULTS)], FAULTS[(offset - index) % len(FAULTS)]

                    history = [revoked[i % 2] for i in range(count)]
                    history.append(proposal(signals[count % 2], router, target))
                    expected = history, [FULL] * (count + 1), other_world if count % 2 else world
                    if execute:
                        actual = real_run(profile, context, wiring, router, pair, count + 2,
                                          churn=True, late_flips=count)
                        check_replay(actual, expected, "local recovery after the failed prefix")
                    coverage["prefix_recovery_cases"].record([key, offset, expected])
                    examples.setdefault("prefix_recovery", [key, offset, expected])

                for boundary in range(1, COMMIT + 1):
                    stops_at = max(boundary, FIRST_PROBE)
                    if stops_at == COMMIT:
                        failure = "commit_revoked"
                    elif stops_at == CONFIRM:
                        failure = "confirm_revoked"
                    else:
                        failure = "probe_revoked"
                    canceled = proposal(signal, router, target, failure=failure,
                                        probes=min(stops_at - FIRST_PROBE, FRAME_SIZE))
                    expected = [canceled, complete], [FULL[:stops_at + 1], FULL], world
                    if execute:
                        actual = real_run(profile, context, wiring, router, lambda _: (Faults(), Faults()),
                                          3, aba=boundary)
                        check_replay(actual, expected, "a selected change and restoration revoke the old attempt")
                    coverage["aba_revocation_cases"].record([key, boundary, expected])

                # Two traversals witness a loop: same physical state, no action, fresh local state at open.
                expected = list(revoked) * 2, [FULL] * 4, world
                if execute:
                    actual = real_run(profile, context, wiring, router, lambda _: (Faults(), Faults()),
                                      4, churn=True, late_flips=None)
                    check_replay(actual, expected, "repeatable fair-step cycle without commit")
                coverage["late_flip_cycle_cases"].record([key, expected])
                examples.setdefault("late_flip_cycle", [key, expected])

                legacy = legacy_obstruction(profile, context, wiring, router, execute=execute)
                coverage["legacy_churn_cases"].record([key, legacy])
                examples.setdefault("legacy_churn", [key, legacy])

    grids = {name: digest.summary() for name, digest in coverage.items()}
    for name, row in grids.items():
        check_replay(row["cases"], plan[name], f"preregistered {name}")
    return grids, examples


def evidence(framework_path, permit_path, *, execute):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    check_replay(COMMIT + 1, len(plan["boundaries"]), "admitted operations in a full attempt")
    framework = load(framework_path, plan["framework_sha256"])
    permit = load(permit_path, plan["permit_sha256"])
    classes = {profile: framework["summary"]["formed_seed_classes"][profile]
               for profile in ("standard", "repaired")}
    check_replay(classes, {"standard": CAPACITY, "repaired": CAPACITY}, "all formed seeds")
    check_replay(permit["seed_classes"], classes, "same permit deployment scope")
    grids, examples = matrix(framework, plan, execute=execute)
    return {"study": "framework-local-progress", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "source": {key: plan[key] for key in ("framework_sha256", "permit_sha256")},
            "seed_classes": classes, "operations_per_full_attempt": len(FULL), "grid": grids, "examples": examples}


def verify_progress(stored, framework_path, permit_path):
    expected = read_json(canonical_json(evidence(framework_path, permit_path, execute=False)))
    check_replay(stored, expected, "local progress under continuing changes")
    return expected["grid"]["irrelevant_churn_cases"]["cases"]

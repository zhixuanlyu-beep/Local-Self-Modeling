"""Independent replay of revocation at every separated operation boundary."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path

from .evidence import check_replay
from .framework import BITS, CAPACITY, CONTEXTS, SLOTS, BodyEpisode, assemble
from .framework_drift import MAX_ATTEMPTS, Revision
from .framework_drift_study import load, toggle
from .framework_local_check_study import reference_preparation, schedules
from .framework_noise import ACQUISITION_SIZE, FRAME_SIZE, Faults
from .framework_noise_study import EvidenceDigest, placements, reference_word
from .framework_permit import COMMIT, CONFIRM, FIRST_PROBE, OPEN, PermitBody, control
from .framework_study import accepted
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "framework-permit.json"
NO_FAULT = Faults()


def stressed(context):
    initial, actuator = context[:2], context[2]
    changed = toggle(initial, actuator)
    return (
        (Revision(0, FIRST_PROBE + 2, changed), Revision(1, COMMIT, initial)),
        (Revision(0, CONFIRM, changed), Revision(0, CONFIRM, initial)),
    )


def reference(profile, context, candidate, router, script, fault, *, override=False):
    body = context[:2]
    actuator = context[2]
    events = defaultdict(list)
    for event in script:
        events[event.attempt, event.boundary].append(event.body)
    changes = 0

    def advance(attempt, boundary):
        nonlocal body, changes
        revoked = False
        for next_body in events[attempt, boundary]:
            revoked |= next_body[actuator] != body[actuator]
            body = next_body
            changes += 1
        return revoked

    history = []
    for attempt in range(MAX_ATTEMPTS):
        def body_at(boundary):
            advance(attempt, boundary)
            return body

        step = reference_preparation(profile, context, candidate, router, fault, body_at, override=override)
        history.append(step)
        if "failure" in step:
            continue
        advance(attempt, OPEN)
        step["probes"] = 0
        for slot in range(FRAME_SIZE):
            if advance(attempt, FIRST_PROBE + slot):
                step["failure"] = "probe_revoked"
                break
            step["probes"] += 1
        else:
            if advance(attempt, CONFIRM):
                step["failure"] = "confirm_revoked"
            elif body[actuator] != step["predicted_effect"]:
                step["failure"] = "effect_mismatch"
            elif advance(attempt, COMMIT):
                step["failure"] = "commit_revoked"
            else:
                step["failure"] = None
                return {"status": "fired", "outcome": int(body[actuator] != step["command"]),
                        "history": history, "revisions": changes}
    return {"status": "exhausted", "outcome": None, "history": history, "revisions": changes}


def probe_matrix(*, execute):
    out = EvidenceDigest()
    for effect, prediction, command, (flip, erase) in product(BITS, BITS, BITS, placements(FRAME_SIZE)):
        result = int(effect != command) if effect == prediction else None
        if execute:
            body = PermitBody("standard", (effect, 0), 0)
            ticket = body.open()
            fault = Faults(flip, erase)
            for position in range(FRAME_SIZE):
                check_replay(body.probe(ticket, position, fault), True, "probe of current permit")
            check_replay(body.confirm(ticket, prediction, command),
                         "effect_mismatch" if result is None else None, "physical prediction")
            check_replay(body.fire(ticket), result, "bound command")
            check_replay(body.fire(ticket), None, "single use of permit")
        out.record([effect, prediction, command, flip, erase,
                    reference_word([effect] * FRAME_SIZE, flip, erase), result])
    return out.summary()


def matrix(baseline, plan, *, execute):
    reliable, stress, interventions = EvidenceDigest(), EvidenceDigest(), EvidenceDigest()
    acquisition_faults = [Faults(*row) for row in placements(ACQUISITION_SIZE)]
    probe_faults = [Faults(*row) for row in placements(FRAME_SIZE)]
    failure_counts = Counter()
    for profile in ("standard", "repaired"):
        for candidate, router in accepted(baseline["profiles"][profile]["candidate_receipts"]).items():
            wiring = assemble(candidate, SLOTS)
            for context in CONTEXTS:
                goal = context[3]

                def compare(events, fault, probe_fault, override=False):
                    expected = reference(profile, context, candidate, router, events, fault, override=override)
                    if execute:
                        actual = control(profile, context, wiring, router, events, fault, probe_fault,
                                         override=override)
                        check_replay(actual, expected, f"{profile}/{candidate}/{context} permit replay")
                    check_replay(expected["status"], "exhausted" if override else "fired", "permit progress")
                    check_replay(expected["outcome"], None if override else goal, "permitted outcome")
                    if not override and len(expected["history"]) - 1 > expected["revisions"]:
                        raise ValueError("cancellation requires an actual body change")
                    return expected

                count = 0
                for events in schedules(context[:2], COMMIT):
                    result = compare(events, NO_FAULT, NO_FAULT)
                    for row in result["history"][:-1]:
                        failure_counts[row["failure"]] += 1
                    reliable.record([profile, candidate, context,
                                     [[r.attempt, r.boundary, r.body] for r in events], result])
                    count += 1
                check_replay(count, plan["schedules_per_context"], "all separated boundary classes")

                for index, fault in enumerate(acquisition_faults):
                    probe_fault = probe_faults[index % len(probe_faults)]
                    label = [profile, candidate, context, fault.flip, fault.erase, probe_fault.flip, probe_fault.erase]
                    for ordinal, events in enumerate(stressed(context)):
                        stress.record([label, ordinal, compare(events, fault, probe_fault)])
                    interventions.record([label, compare((), fault, probe_fault),
                                          compare((), fault, probe_fault, override=True)])
    return {
        "reliable_cases": {**reliable.summary(), "cancellations": dict(failure_counts)},
        "noisy_stress_cases": stress.summary(), "stable_intervention_pairs": interventions.summary(),
    }


def controls(*, execute):
    result = {
        "unrevoked_command": {"confirmed_effect": 0, "effect_after_change": 1,
                              "command": 0, "target": 0, "outcome": 1},
        "revoked_and_restored": {"outcome_on_old_permit": None, "fresh_permit_outcome": 0,
                                "duplicate_commit_outcome": None},
    }
    if execute:
        observed = BodyEpisode("standard", (1, 0, 0, 0))._apply(0, 0)
        check_replay(observed, result["unrevoked_command"]["outcome"], "old command without revocation")
        body = PermitBody("standard", (0, 0), 0)
        old = body.open()
        for position in range(FRAME_SIZE):
            body.probe(old, position, NO_FAULT)
        check_replay(body.confirm(old, 0, 0), None, "first confirmation")
        body.revise((1, 0))
        body.revise((0, 0))
        check_replay(body.fire(old), None, "the return cannot reactivate an old permit")
        fresh = body.open()
        for position in range(FRAME_SIZE):
            body.probe(fresh, position, NO_FAULT)
        check_replay(body.confirm(fresh, 0, 0), None, "fresh confirmation")
        check_replay([body.fire(fresh), body.fire(fresh)], [0, None], "one short commit")
    return result


def evidence(framework_path, local_check_path, *, execute):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    framework = load(framework_path, plan["framework_sha256"])
    local_check = load(local_check_path, plan["local_check_sha256"])
    classes = {profile: framework["summary"]["formed_seed_classes"][profile]
               for profile in ("standard", "repaired")}
    check_replay(classes, {"standard": CAPACITY, "repaired": CAPACITY}, "covered seeds")
    check_replay(local_check["seed_classes"], classes, "reference local check scope")
    grids = matrix(framework, plan, execute=execute)
    grids["permit_frame_cases"] = probe_matrix(execute=execute)
    for name, row in grids.items():
        check_replay(row["cases"], plan[name], f"preregistered {name}")
    return {"study": "framework-permit", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "source": {key: plan[key] for key in ("framework_sha256", "local_check_sha256")},
            "seed_classes": classes, "grid": grids, "controls": controls(execute=execute)}


def verify_permit(stored, framework_path, local_check_path):
    expected = read_json(canonical_json(evidence(framework_path, local_check_path, execute=False)))
    check_replay(stored, expected, "revocable permit evidence")
    return expected["grid"]["reliable_cases"]["cases"]

"""Exhaustive revision-placement checks using an independent epoch oracle."""

from collections import Counter
import gzip
from hashlib import sha256
from itertools import groupby, product
from pathlib import Path

from .evidence import check_replay
from .framework import BITS, CAPACITY, CONTEXTS, SLOTS, BodyEpisode, assemble
from .framework_drift import ACT, MAX_ATTEMPTS, SEAL, Revision, control
from .framework_noise import ACQUISITION_SIZE, Faults
from .framework_noise_study import EvidenceDigest, placements
from .framework_reference import course
from .framework_study import accepted
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "framework-drift.json"
WORLDS = tuple(product(BITS, repeat=2))


def load(path, fingerprint):
    blob = path.read_bytes()
    check_replay(sha256(blob).hexdigest(), fingerprint, "pinned framework archive")
    return read_json(gzip.decompress(blob))


def histories(initial):
    yield ()
    for first in WORLDS:
        if first == initial:
            continue
        for boundary in range(ACT + 1):
            rev = Revision(0, boundary, first)
            yield (rev,)
            for second in WORLDS:
                if second == first:
                    continue
                yield rev, Revision(0, boundary, second)
                for resumed in range(ACT + 1):
                    yield rev, Revision(1, resumed, second)


def toggle(body, actuator):
    return tuple(value ^ (i == actuator) for i, value in enumerate(body))


def stressed_histories(context):
    body, actuator = context[:2], context[2]
    changed = toggle(body, actuator)
    return (
        (Revision(0, ACT, changed), Revision(1, ACT, toggle(changed, 1 - actuator))),
        (Revision(0, 7, changed), Revision(0, 7, body)),
    )


def exact(profile, context, candidate, router, revisions, *, override=False):
    """Each entered revision boundary invalidates exactly one current attempt."""
    body = context[:2]
    actuator, target = context[2:]
    generation = 0
    rows = []
    for (attempt, boundary), events in groupby(revisions, key=lambda event: (event.attempt, event.boundary)):
        if attempt != len(rows):
            raise ValueError("oracle histories put one invalidated boundary in each involved attempt")
        previous = generation
        if boundary == ACT:
            signal, _ = course(profile, candidate, (*body, actuator, target))
            command = router[2 * int(signal != override) + target]
        else:
            signal = command = None
        for event in events:
            body = event.body
            generation += 1
        observed = min(boundary + 1, ACQUISITION_SIZE)
        rows.append([previous, generation, boundary, observed, signal, command])
    if len(rows) == MAX_ATTEMPTS:
        return {"status": "exhausted", "outcome": None, "history": rows}
    signal, _ = course(profile, candidate, (*body, actuator, target))
    command = router[2 * int(signal != override) + target]
    rows.append([generation, generation, None, ACQUISITION_SIZE, signal, command])
    return {"status": "fired", "outcome": int(body[actuator] != command), "history": rows}


def record(digest, counters, case, recorded):
    check_replay(recorded["status"], "fired", "successful guarded action")
    check_replay(sum(row[2] is None for row in recorded["history"]), 1, "exactly one authorized action")
    digest.record([case, recorded])
    counters[str(len(recorded["history"]))] += 1


def evaluate_grid(baseline, plan, *, execute):
    clean, noisy = EvidenceDigest(), EvidenceDigest()
    attempts = {"reliable": Counter(), "noisy_pairs": Counter()}
    no_fault = Faults()
    for profile in ("standard", "repaired"):
        rows = baseline["profiles"][profile]["candidate_receipts"]
        for candidate, router in accepted(rows).items():
            wiring = assemble(candidate, SLOTS)
            for context in CONTEXTS:
                checked = 0
                for revisions in histories(context[:2]):
                    reference = exact(profile, context, candidate, router, revisions)
                    actual = (control(profile, context, wiring, router, revisions, no_fault)
                              if execute else reference)
                    check_replay(actual, reference, "reliable revision oracle")
                    check_replay(actual["outcome"], context[3], "reliable task outcome")
                    schedule = [[event.attempt, event.boundary, event.body] for event in revisions]
                    record(clean, attempts["reliable"], [profile, candidate, context, schedule], actual)
                    checked += 1
                check_replay(checked, plan["reliable_schedules_per_context"], "exhaustive revision schedule count")

                for interruptions, revisions in enumerate(stressed_histories(context)):
                    normal = exact(profile, context, candidate, router, revisions)
                    override = exact(profile, context, candidate, router, revisions, override=True)
                    for flip, erase in placements(ACQUISITION_SIZE):
                        if execute:
                            fault = Faults(flip, erase)
                            check_replay(control(profile, context, wiring, router, revisions, fault), normal,
                                         "joint revision and noise oracle")
                            check_replay(control(profile, context, wiring, router, revisions, fault, override=True),
                                         override, "matched intervention after reacquisition")
                        check_replay([normal["outcome"], override["outcome"]], [context[3], 1 - context[3]],
                                     "physical control and matched intervention")
                        key = [profile, candidate, context, interruptions, flip, erase]
                        record(noisy, attempts["noisy_pairs"], [key, override], normal)
    return {
        "reliable": {**clean.summary(), "attempt_counts": dict(attempts["reliable"])},
        "noisy_pairs": {**noisy.summary(), "attempt_counts": dict(attempts["noisy_pairs"])},
    }


def controls(baseline, *, execute):
    context = (0, 0, 0, 0)
    candidate, router = next(iter(accepted(baseline["profiles"]["standard"]["candidate_receipts"]).items()))
    wiring = assemble(candidate, SLOTS)
    stale = exact("standard", context, candidate, router, ())["history"][-1][-1]
    changed = (1, 0)
    unsafe_effect = int(changed[context[2]] != stale)
    if execute:
        actual = BodyEpisode("standard", (*changed, *context[2:]))
        check_replay(actual._apply(context[2], stale), unsafe_effect, "silent late change")
    revisions = (Revision(0, ACT, changed), Revision(1, ACT, (0, 0)), Revision(2, ACT, changed))
    exhausted = exact("standard", context, candidate, router, revisions)
    if execute:
        check_replay(control("standard", context, wiring, router, revisions, Faults()),
                     exhausted, "retry budget with no physical action")
    check_replay(exhausted["status"], "exhausted", "retry exhaustion")
    check_replay(unsafe_effect, 1 - context[3], "unguarded impossibility")
    return {"silent_change": {"initial": context, "later_body": changed, "stale_command": stale,
                              "unguarded_outcome": unsafe_effect}, "retry_exhaustion": exhausted}


def evidence(framework_path, noise_path, *, execute):
    raw_plan = PLAN.read_bytes()
    plan = read_json(raw_plan)
    baseline = load(framework_path, plan["framework_archive_sha256"])
    noise = load(noise_path, plan["noise_archive_sha256"])
    coverage = {profile: noise["formation"]["profiles"][profile]["formed"]
                for profile in ("standard", "repaired")}
    check_replay(coverage, {"standard": CAPACITY, "repaired": CAPACITY}, "formed seed classes")
    grid = evaluate_grid(baseline, plan, execute=execute)
    for name, row in grid.items():
        check_replay(row["cases"], plan[f"{name}_cases"] if name == "reliable" else plan[name],
                     "preregistered drift coverage")
    return {
        "study": "framework-drift", "version": plan["version"], "plan_sha256": sha256(raw_plan).hexdigest(),
        "source": {key: plan[key] for key in ("framework_archive_sha256", "noise_archive_sha256")},
        "seed_classes": coverage, "grid": grid, "controls": controls(baseline, execute=execute),
    }


def verify_drift(stored, framework_path, noise_path):
    required = read_json(canonical_json(evidence(framework_path, noise_path, execute=False)))
    check_replay(stored, required, "body-change evidence")
    return required["grid"]["reliable"]["cases"]

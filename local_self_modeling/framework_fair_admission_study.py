"""Compare admitted operations with an independent FIFO timing calculation."""

from hashlib import sha256
from itertools import combinations_with_replacement, permutations, product
from pathlib import Path

from .evidence import check_replay
from .framework import BITS, CAPACITY, CONTEXTS, SLOTS, assemble
from .framework_drift_study import load
from .framework_fair_admission import ActuatorQueue
from .framework_local_progress import COMMIT
from .framework_local_progress_study import FAULTS, proposal
from .framework_noise import Faults
from .framework_noise_study import EvidenceDigest
from .framework_reference import course
from .framework_study import accepted
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "framework-fair-admission.json"


def serial_receipts(arrivals, initial, signals, router, duration):
    """Use only the previous completion time and the last admitted write."""
    effect = initial
    finish = 0
    rows = []
    for ticket, (arrival, kind, value) in enumerate(arrivals):
        finish = max(finish, arrival)
        if kind == "write":
            effect = value
            finish += 1
            result = value
        else:
            finish += duration
            result = proposal(signals[effect], router, value)
        rows.append([finish, ticket, kind, result])
    return rows


def runtime(lane, arrivals, acquisition_fault, probe_fault, until, before_step=None):
    results = []
    index = 0
    for tick in range(until):
        while index < len(arrivals) and arrivals[index][0] == tick:
            _, kind, value = arrivals[index]
            if kind == "write":
                ticket = lane.enqueue_write(value)
            else:
                ticket = lane.enqueue_action(value, acquisition_fault, probe_fault)
            check_replay(ticket, index, "FIFO arrival ticket")
            index += 1
        if before_step is not None:
            before_step(tick)
        completed = lane.step()
        if completed is not None:
            results.append([tick + 1, completed.ticket, completed.kind, completed.result])
    check_replay(index, len(arrivals), "all submitted jobs entered the lane")
    check_replay(lane.pending, False, "all submitted jobs completed")
    check_replay(lane.step(), None, "receipts cannot be repeated")
    return results


def short_arrivals(effect, target):
    jobs = ("write", effect), ("action", target), ("write", 1 - effect), ("action", 1 - target)
    for order, times in product(permutations(jobs), combinations_with_replacement(range(3), len(jobs))):
        yield [(tick, kind, value) for tick, (kind, value) in zip(times, order)]


def pressure(key, wiring, router, signals, duration, out, *, execute):
    profile, _, context = key
    actuator, target = context[2:]
    initial, independent = context[actuator], context[1 - actuator]
    arrivals = [(0, "action", target)]
    for tick in range(duration + 1):
        arrivals.append((tick, "write", initial ^ ((tick + 1) % 2)))
    arrivals.append((duration, "action", 1 - target))
    expected = serial_receipts(arrivals, initial, signals, router, duration)
    check_replay([row[0] for row in expected[:2]], [duration, duration + 1], "head action and oldest write bound")
    for acq, probe in product(FAULTS, repeat=2):
        if execute:
            lane = ActuatorQueue(profile, actuator, initial, wiring, router)
            other = ActuatorQueue(profile, 1 - actuator, independent, wiring, router)

            def other_step(tick):
                if tick < duration:
                    value = independent ^ ((tick + 1) % 2)
                    ticket = other.enqueue_write(value)
                    result = other.step()
                    check_replay([result.ticket, result.kind, result.result], [ticket, "write", value],
                                 "unrelated writes complete while the selected action is active")

            result = runtime(lane, arrivals, acq, probe, expected[-1][0], other_step)
            check_replay(result, expected, "continuous write pressure on both lanes")
        out.record([key, acq.flip, acq.erase, probe.flip, probe.erase, expected])
    return arrivals, expected


def unmediated(profile, context, wiring, router, signals, duration, *, execute):
    actuator, target = context[2:]
    start = context[actuator]
    pair = [proposal(signals[effect], router, target, failure="commit_revoked") for effect in (start, 1 - start)]
    expected = [[(index + 1) * duration, index, "action", result]
                for index, result in enumerate(pair * 2)]
    if execute:
        lane = ActuatorQueue(profile, actuator, start, wiring, router)
        arrivals = [(0, "action", target)] * 4

        def bypass(tick):
            if tick % duration == COMMIT:
                world = [0, 0]
                world[actuator] = start ^ ((tick // duration + 1) % 2)
                lane._body.revise(tuple(world))

        actual = runtime(lane, arrivals, Faults(), Faults(), expected[-1][0], bypass)
        check_replay(actual, expected, "a physical change can bypass admission and repeat indefinitely")
    return expected


def evidence(framework_path, progress_path, *, execute):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    framework = load(framework_path, plan["framework_sha256"])
    progress = load(progress_path, plan["local_progress_sha256"])
    duration = plan["operations_per_action"]
    check_replay(duration, progress["operations_per_full_attempt"], "bounded action operation count")
    profiles = ("standard", "repaired")
    classes = {profile: framework["summary"]["formed_seed_classes"][profile] for profile in profiles}
    check_replay(classes, dict.fromkeys(profiles, CAPACITY), "all formed seeds")
    check_replay(classes, progress["seed_classes"], "same local progress scope")
    grid = {name: EvidenceDigest() for name in (
        "continuous_pressure_cases", "short_interleaving_cases", "unmediated_cycle_cases",
    )}
    examples = {}
    for profile in profiles:
        for candidate, router in accepted(framework["profiles"][profile]["candidate_receipts"]).items():
            wiring = assemble(candidate, SLOTS)
            for context in CONTEXTS:
                actuator, target = context[2:]
                initial = context[actuator]
                signals = []
                for effect in BITS:
                    revised = list(context)
                    revised[actuator] = effect
                    signal, _ = course(profile, candidate, revised)
                    check_replay(router[2 * signal:2 * signal + 2], [effect, 1 - effect], "retained local effect map")
                    signals.append(signal)

                key = [profile, candidate, context]
                arrivals, stressed = pressure(key, wiring, router, signals, duration,
                                              grid["continuous_pressure_cases"], execute=execute)
                examples.setdefault("continuous_pressure", [key, arrivals, stressed])

                for arrivals in short_arrivals(initial, target):
                    expected = serial_receipts(arrivals, initial, signals, router, duration)
                    if execute:
                        lane = ActuatorQueue(profile, actuator, initial, wiring, router)
                        actual = runtime(lane, arrivals, Faults(), Faults(), expected[-1][0])
                        check_replay(actual, expected, "all short arrival orders and times")
                    grid["short_interleaving_cases"].record([key, arrivals, expected])

                cycle = unmediated(profile, context, wiring, router, signals, duration, execute=execute)
                grid["unmediated_cycle_cases"].record([key, cycle])
                examples.setdefault("unmediated_cycle", [key, cycle])

    results = {name: item.summary() for name, item in grid.items()}
    for name, row in results.items():
        check_replay(row["cases"], plan[name], f"preregistered {name}")
    return {"study": "framework-fair-admission", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "source": {key: plan[key] for key in ("framework_sha256", "local_progress_sha256")},
            "seed_classes": classes, "operations_per_action": duration, "grid": results, "examples": examples}


def verify_admission(stored, framework_path, progress_path):
    expected = read_json(canonical_json(evidence(framework_path, progress_path, execute=False)))
    check_replay(stored, expected, "fair local admission evidence")
    return sum(row["cases"] for row in expected["grid"].values())

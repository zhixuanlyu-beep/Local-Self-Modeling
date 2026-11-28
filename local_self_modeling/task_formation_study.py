"""Replay exact task-formation policies and their finite obstructions."""

from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

from .diagnosis import Experiment, adaptive_policy, shortest_fixed_probes
from .evidence import check_replay
from .formation import adaptive_branching, hidden_twins
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .task_formation import Task, form, synthesize, verify_certificate
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "task-formation.json"
BITS = 0, 1
BINARY = "0", "1"
MAPS = tuple(product(BITS, repeat=2))


def binary_task(plant, effects):
    return Task(plant, BINARY, BINARY, {state: (str(effect), str(1 - effect)) for state, effect in effects.items()})


def examples():
    twins = hidden_twins(structural_target=True)
    yield "hidden_twins", binary_task(twins, dict.fromkeys(twins.transitions, 0))

    states = ("a", "b", "c")
    transitions = {state: ((int(state == "c"), state),) for state in states}
    partial = Experiment(("sense",), frozenset(states), dict(zip(states, states)), transitions)
    yield "partial_identification", binary_task(partial, dict(zip(states, (0, 0, 1))))

    adaptive = adaptive_branching()
    yield "adaptive_only", binary_task(adaptive, {state: int(label[1]) for state, label in adaptive.labels.items()})

    labels, probes, outcomes = {}, {}, {}
    for world in BITS:
        initial, left, right = (f"{world}:{phase}" for phase in ("start", "left", "right"))
        labels.update(dict.fromkeys((initial, left, right), str(world)))
        probes[initial] = (world, left), (world, right)
        probes[left], probes[right] = ((0, left),) * 2, ((0, right),) * 2
        outcomes[initial] = None, None
        outcomes[left] = ("0", None) if world == 0 else (None, "0")
        outcomes[right] = ("1", None) if world == 0 else (None, "1")
    early = Experiment(("lock_left", "lock_right"), frozenset({"0:start", "1:start"}), labels, probes)
    yield "early_only", Task(early, BINARY, BINARY, outcomes)

    same = Experiment(("sense",), frozenset(states), dict(zip(states, states)),
                      {state: ((0, state),) for state in states})
    outcomes = {state: tuple(None if i == j else "reach" for j in range(3)) for i, state in enumerate(states)}
    yield "pairwise_trap", Task(same, ("reach",), ("left", "center", "right"), outcomes)


def describe(task):
    return {"initial": sorted(task.plant.initial), "labels": task.plant.labels, "probes": task.plant.actions,
            "transitions": task.plant.transitions, "commands": task.commands, "goals": task.goals,
            "outcomes": task.outcomes}


def replay(task, certificate):
    if certificate["initial_rank"] is None:
        return []
    runs = []
    for start in sorted(task.plant.initial):
        actual = start

        def probe(name):
            nonlocal actual
            index = task.plant.actions.index(name)
            measured, actual = task.plant.transitions[actual][index]
            return measured

        model, trace = form(task, certificate, probe)
        after = {}
        for goal in certificate["goals"]:
            command = model[goal]
            achieved = task.outcomes[actual][task.commands.index(command)]
            check_replay(achieved, goal, "frozen model succeeds after the goal is revealed")
            after[goal] = [command, achieved]
        runs.append({"initial": start, "trace": trace, "frozen_model": model, "physical_state": actual, "tasks": after})
    check_replay(max(len(row["trace"]) for row in runs), certificate["initial_rank"], "worst case attains the rank")
    return runs


def solve_case(task):
    late = synthesize(task)
    verify_certificate(task, late)
    known = {}
    for goal in task.goals:
        cert = synthesize(task, (goal,))
        verify_certificate(task, cert, (goal,))
        known[goal] = cert
    _, structural, _ = adaptive_policy(task.plant)
    return late, known, structural.get(task.plant.initial)


def fixture_cases():
    results = {}
    expected = {"hidden_twins": (0, None), "partial_identification": (1, None), "adaptive_only": (2, 2),
                "early_only": (None, 1), "pairwise_trap": (None, None)}
    for name, task in examples():
        late, known, structural = solve_case(task)
        check_replay((late["initial_rank"], structural), expected[name], f"designated comparison {name}")
        fixed = shortest_fixed_probes(task.plant, terminal=lambda belief: task.ready(belief, task.goals))
        entry = {"plant": describe(task), "late": late, "known": known, "identification_rank": structural,
                 "shortest_fixed_probes": fixed, "late_runs": replay(task, late),
                 "known_runs": {goal: replay(task, certificate) for goal, certificate in known.items()}}
        if name == "adaptive_only":
            check_replay(fixed, None, "only feedback-dependent probes work")
        if name == "early_only":
            check_replay([known[goal]["initial_rank"] for goal in task.goals], [1, 1], "early goals work separately")
        if name == "pairwise_trap":
            pairs = {f"{a},{b}": list(task.common(frozenset({a, b}), "reach"))
                     for a, b in (("a", "b"), ("a", "c"), ("b", "c"))}
            check_replay(all(pairs.values()), True, "every pair shares a command")
            entry["pairwise_common_commands"] = pairs
        results[name] = entry
    return results


def latch_task(worlds):
    """Two immutable bodies, each with a hidden phase and optional change."""
    layout = {key: f"{key[0]}:{key[1]}" for key in product(BITS, repeat=2)}
    labels, transitions, outcomes = {}, {}, {}
    for (world, phase), name in layout.items():
        changes, sensor, response, works = worlds[world]
        labels[name] = str(world)
        transitions[name] = (sensor[phase], name), (0, layout[world, phase ^ changes])
        outcomes[name] = tuple(str(response[phase] ^ (route & works)) for route in BITS)
    plant = Experiment(("sense", "change"), frozenset(layout.values()), labels, transitions)
    return Task(plant, BINARY, BINARY, outcomes)


def census(plan):
    worlds = tuple(product(BITS, MAPS, MAPS, BITS))
    check_replay(len(worlds), plan["worlds_per_position"], "all local physical configurations")
    digest, categories, horizons = EvidenceDigest(), Counter(), Counter()
    for pair in product(worlds, repeat=2):
        task = latch_task(pair)
        late, known, structural = solve_case(task)
        rank = late["initial_rank"]
        early = all(cert["initial_rank"] is not None for cert in known.values())
        categories["late_formation"] += rank is not None
        categories["each_goal_known_in_advance"] += early
        categories["structural_identification"] += structural is not None
        categories["late_formation_without_identification"] += rank is not None and structural is None
        categories["identification_without_late_formation"] += structural is not None and rank is None
        categories["early_only"] += early and rank is None
        if rank is not None:
            horizons[str(rank)] += 1
            check_replay(early, True, "late formation implies every early goal works")
        runs = replay(task, late)
        known_runs = {goal: replay(task, certificate) for goal, certificate in known.items()}
        digest.record([pair, late, known, structural, runs, known_runs])
    check_replay(digest.count, plan["finite_plant_cases"], "preregistered finite plant census")
    return {**digest.summary(), "totals": dict(categories), "late_ranks": dict(horizons)}


def evidence(native_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(native_path, plan["native_recovery_sha256"])
    check_replay(source["study"], "framework-native-recovery", "continuity with native repair study")
    fixtures = fixture_cases()
    check_replay(list(fixtures), plan["fixtures"], "preregistered separations")
    return {"study": "task-formation", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "native_recovery_sha256": plan["native_recovery_sha256"], "fixtures": fixtures, "census": census(plan)}


def verify_task_formation(stored, native_path):
    expected = read_json(canonical_json(evidence(native_path)))
    check_replay(stored, expected, "task formation and obstruction evidence")
    return expected["census"]["cases"]

"""Replay preparation/feedback frontiers against every physical start and goal."""

from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

from .diagnosis import Experiment
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .task_formation_study import BINARY, BITS, MAPS, examples, latch_task
from .task_sequence import SequenceTask, act, prepare, synthesize_sequence, verify_sequence
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "task-sequence.json"


def prepared_route(*, long_opening):
    fresh = []
    probes, commands, labels = {}, {}, {}
    goals = {goal: set() for goal in BINARY}
    menu = ("open", "left", "right") if long_opening else ("left", "right")
    for world in BITS:
        names = {state: f"{world}:{state}" for state in ("start", "middle", "opened", "zero", "one", "lost")}
        fresh.append(names["start"])
        labels.update(dict.fromkeys(names.values(), str(world)))
        for phase, state in names.items():
            detected = "opened" if long_opening and phase == "start" else phase
            probes[state] = ((world, names[detected]),)
            if phase in ("zero", "one", "lost"):
                commands[state] = ((0, state),) * len(menu)
                continue
            if not long_opening or phase == "opened":
                selected = [(route ^ world, names["one" if route ^ world else "zero"]) for route in BITS]
            else:
                selected = [(0, names["lost"])] * 2
            if long_opening:
                opening = (0, names["middle"]) if phase == "start" else (world, names["opened"])
                commands[state] = (opening, *selected)
            else:
                commands[state] = tuple(selected)
        goals["0"].add(names["zero"])
        goals["1"].add(names["one"])
    plant = Experiment(("prepare",), frozenset(fresh), labels, probes)
    return SequenceTask(plant, menu, commands, {goal: frozenset(states) for goal, states in goals.items()})


def examples_sequence():
    # When a toggle is observable it supplies the distinction needed to stop.
    states = frozenset(BINARY)
    plant = Experiment((), states, {state: state for state in states}, {state: () for state in states})
    toggles = {state: ((1 - int(state), str(1 - int(state))),) for state in states}
    yield "feedback_only", SequenceTask(plant, ("toggle",), toggles, {goal: frozenset({goal}) for goal in BINARY})

    yield "strict_tradeoff", prepared_route(long_opening=True)
    yield "prepare_essential", prepared_route(long_opening=False)

    # Two blind commands can succeed by first synchronizing both physical starts.
    blind = {"a": ("zero", "lost"), "b": ("zero", "lost"), "zero": ("zero", "one"),
             "one": ("zero", "one"), "lost": ("lost", "lost")}
    plant = Experiment((), frozenset({"a", "b"}), {state: state for state in blind}, {state: () for state in blind})
    yield "blind_multistep", SequenceTask(plant, ("reset", "advance"),
                                         {state: tuple((0, dest) for dest in row) for state, row in blind.items()},
                                         {"0": frozenset({"zero"}), "1": frozenset({"one"})})

    source = dict(examples())["early_only"]
    probes = dict(source.plant.transitions)
    labels = dict(source.plant.labels)
    completed = {goal: f"done:{goal}" for goal in source.goals}
    commands = {state: tuple((0, completed.get(outcome, "lost")) for outcome in row)
                for state, row in source.outcomes.items()}
    for state in (*completed.values(), "lost"):
        probes[state] = ((0, state),) * len(source.plant.actions)
        commands[state] = ((0, state),) * len(source.commands)
        labels[state] = state
    plant = Experiment(source.plant.actions, source.plant.initial, labels, probes)
    yield "late_trap", SequenceTask(plant, source.commands, commands,
                                    {goal: frozenset({state}) for goal, state in completed.items()})


def describe(task):
    return {"initial": sorted(task.probes.initial), "labels": task.probes.labels,
            "probes": task.probes.actions, "probe_transitions": task.probes.transitions,
            "commands": task.commands, "control_transitions": task.transitions,
            "goals": {goal: sorted(states) for goal, states in task.goals.items()}}


def replay(task, certificate):
    rows = []
    for probes_budget, commands_budget in certificate["frontier"]:
        paths = []
        for start in sorted(task.probes.initial):
            actual = start

            def probe(move):
                nonlocal actual
                symbol, actual = task.probes.transitions[actual][task.probes.actions.index(move)]
                return symbol

            frozen, first = prepare(task, certificate, commands_budget, probe)
            prepared_state = actual
            for goal in certificate["goals"]:
                actual = prepared_state

                def command(move):
                    nonlocal actual
                    symbol, actual = task.transitions[actual][task.commands.index(move)]
                    return symbol

                after, second = act(task, certificate, frozen, goal, command)
                check_replay(actual in after and actual in task.goals[goal], True, "actual physical goal is reached")
                paths.append({"start": start, "goal": goal, "frozen": sorted(frozen), "probes": first,
                              "commands": second, "final": actual})
        worst = max(len(row["probes"]) for row in paths), max(len(row["commands"]) for row in paths)
        check_replay(worst, (probes_budget, commands_budget), "both frontiers are exact worst-case bounds")
        rows.append({"bound": [probes_budget, commands_budget], "paths": paths})
    return rows


def solve(task, *, blind=False, goals=None):
    cert = synthesize_sequence(task, blind=blind, goals=goals)
    verify_sequence(task, cert, blind=blind, goals=goals)
    return {"certificate": cert, "runs": replay(task, cert)}


def fixture_cases():
    expected = {"feedback_only": ([[0, 2]], []), "strict_tradeoff": ([[1, 1], [0, 3]], [[1, 1]]),
                "prepare_essential": ([[1, 1]], [[1, 1]]), "blind_multistep": ([[0, 2]], [[0, 2]]),
                "late_trap": ([], [])}
    report = {}
    for name, task in examples_sequence():
        observed, blind = solve(task), solve(task, blind=True)
        result = observed["certificate"]["frontier"], blind["certificate"]["frontier"]
        check_replay(result, expected[name], f"fixture frontiers {name}")
        row = {"plant": describe(task), "feedback": observed, "blind": blind}
        if name == "late_trap":
            known = {goal: solve(task, goals=(goal,)) for goal in task.goals}
            for goal, case in known.items():
                check_replay(case["certificate"]["frontier"], [[1, 1]], f"known goal {goal} can be prepared for")
            row["known_early"] = known
        report[name] = row
    return report


def latch_sequence(worlds):
    task = latch_task(worlds)
    commands = {state: tuple((int(outcome), f"{state.split(':')[0]}:{outcome}") for outcome in row)
                for state, row in task.outcomes.items()}
    goals = {goal: frozenset(state for state in commands if state.endswith(f":{goal}")) for goal in task.goals}
    return SequenceTask(task.plant, task.commands, commands, goals)


def dominated(pair, frontier):
    probes, commands = pair
    return any(p <= probes and c <= commands for p, c in frontier)


def census(plan):
    totals, grid = Counter(), EvidenceDigest()
    worlds = tuple(product(BITS, MAPS, MAPS, BITS))
    for pair in product(worlds, repeat=2):
        task = latch_sequence(pair)
        observed, blind = solve(task), solve(task, blind=True)
        visible, erased = observed["certificate"]["frontier"], blind["certificate"]["frontier"]
        check_replay(all(dominated(row, visible) for row in erased), True, "feedback preserves blind guarantees")
        totals["feedback_winning"] += bool(visible)
        totals["blind_winning"] += bool(erased)
        totals["feedback_only"] += bool(visible) and not erased
        totals["feedback_improves_budget"] += any(not dominated(row, erased) for row in visible)
        totals["feedback_has_preparation_tradeoff"] += len(visible) > 1
        totals["feedback_multistep_necessary"] += bool(visible) and all(c > 1 for _, c in visible)
        totals["feedback_zero_preparation"] += any(p == 0 for p, _ in visible)
        totals["blind_zero_preparation"] += any(p == 0 for p, _ in erased)
        grid.record([pair, observed, blind])
    check_replay(grid.count, plan["finite_plant_cases"], "preregistered binary latch census")
    return {**grid.summary(), "totals": dict(totals)}


def evidence(memory_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(memory_path, plan["task_memory_sha256"])
    check_replay(source["study"], "task-memory", "source finite memory study")
    check_replay(source["census"]["cases"], plan["finite_plant_cases"], "same physical profile census")
    fixtures = fixture_cases()
    check_replay(list(fixtures), plan["fixtures"], "preregistered probe and feedback separations")
    return {"study": "task-sequence", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "task_memory_sha256": plan["task_memory_sha256"], "fixtures": fixtures, "census": census(plan)}


def verify_task_sequence(stored, memory_path):
    expected = read_json(canonical_json(evidence(memory_path)))
    check_replay(stored, expected, "sequential preparation and feedback evidence")
    return expected["census"]["cases"]

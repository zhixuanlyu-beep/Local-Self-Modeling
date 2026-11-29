"""Compare what late tasks force a controller to retain about itself."""

from hashlib import sha256
from itertools import product
from pathlib import Path

from .diagnosis import Experiment
from .evidence import check_replay
from .framework_drift_study import load
from .task_formation import Task
from .task_memory import minimum_memory
from .task_memory_reference import total_machine_exists, verify_controller
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "attribution-memory.json"
BITS = (0, 1)
WORLDS = tuple(f"{b}{e}" for b, e in product(BITS, repeat=2))
ARMS = ("action", "total", "effect", "joint", "paired_action")
CORRECTIONS = tuple(f"flip{a}{b}" for a, b in product(BITS, repeat=2))


def probe(world, command):
    body, environment = map(int, world)
    return environment ^ (body & command)


def task_for(arm):
    if arm not in ARMS:
        raise ValueError(f"unknown attribution task: {arm}")
    plant = Experiment(("probe_0", "probe_1"), frozenset(WORLDS), dict.fromkeys(WORLDS, "mixed"),
                       {world: tuple((probe(world, u), world) for u in BITS) for world in WORLDS})
    if arm in ("action", "paired_action"):
        goals = ("target0", "target1")
        commands = CORRECTIONS
    else:
        goals = ("total", "effect") if arm == "joint" else (arm,)
        commands = tuple(f"{goal}{bit}" for goal in goals for bit in BITS)
    outcomes = {}
    for world in WORLDS:
        body, environment = map(int, world)
        total = probe(world, 1)
        if arm in ("action", "paired_action"):
            row = []
            for command in commands:
                a, b = map(int, command[-2:])
                first, second = environment ^ a, total ^ b
                row.append(goals[second] if arm == "action" or first == second else None)
        else:
            required = {"total": total, "effect": body}
            row = [command[:-1] if int(command[-1]) == required[command[:-1]] else None for command in commands]
        outcomes[world] = tuple(row)
    return Task(plant, goals, commands, outcomes)


def partitions(values):
    if not values:
        yield ()
        return
    head, *tail = values
    for rest in partitions(tail):
        yield ((head,), *rest)
        for index, group in enumerate(rest):
            yield (*rest[:index], (head, *group), *rest[index + 1:])


def trees(budget):
    yield None
    if budget:
        smaller = tuple(trees(budget - 1))
        yield from product(BITS, smaller, smaller)


def path(world, tree):
    history = []
    while tree is not None:
        command, zero, one = tree
        body, env = map(int, world)
        reported = 1 - env if command == body == 1 else env
        history.append(reported)
        tree = (zero, one)[reported]
    return tuple(history)


def signatures(arm, world):
    body, env = map(int, world)
    total = (env + body) % 2
    return {"action": (total,), "total": (total,), "effect": (body,), "joint": (total, body),
            "paired_action": (env, total)}[arm]


def group_decodes_effect(groups):
    return all(len({world[0] for world in group}) == 1 for group in groups)


def frozen_census(arm, task, maximum):
    candidates = tuple(partitions(WORLDS))
    check_replay(len(set(candidates)), 15, "all four-world memory partitions up to renaming")
    passing = []
    for groups in candidates:
        matches = all(len({signatures(arm, world) for world in group}) == 1 for group in groups)
        check_replay(matches, all(task.ready(frozenset(group), task.goals) for group in groups),
                     "independent required signature agrees with all available readouts")
        if matches:
            passing.append(groups)

    budgets, reachable = [], []
    for budget in range(maximum + 1):
        histories = [tuple(path(world, tree) for world in WORLDS) for tree in trees(budget)]
        reachable = []
        for groups in passing:
            slots = {world: i for i, group in enumerate(groups) for world in group}
            for observation_paths in histories:
                pairs = set(zip(observation_paths, (slots[world] for world in WORLDS)))
                if len(pairs) == len(set(observation_paths)):
                    reachable.append(groups)
                    break
        budgets.append({"probes": budget, "trees": len(histories), "frozen_partitions": len(reachable),
                        "minimum_codes": min(map(len, reachable), default=None),
                        "effect_required": all(map(group_decodes_effect, reachable)) if reachable else None})
    return budgets, reachable


def freeze(controller, world, maximum):
    memory, trace = 0, []
    while (command := controller[memory]["probe"]) is not None:
        check_replay(len(trace) < maximum, True, "physical replay stays within the probe budget")
        effect, environment = map(int, world)
        signal = 1 - environment if command == "probe_1" and effect else environment
        trace.append([command, signal])
        memory = dict(controller[memory]["updates"])[signal]
    return memory, trace


def score(arm, world, goal, command):
    effect, environment = map(int, world)
    total = (environment + effect) % 2
    if arm in ("action", "paired_action"):
        a, b = map(int, command[-2:])
        outcome = [(environment + a) % 2, (total + b) % 2]
        target = int(goal[-1])
        return outcome, outcome[1] == target and (arm == "action" or outcome[0] == target)
    answer = int(command[-1])
    return answer, answer == (effect if goal == "effect" else total)


def intervene(arm, task, controller, maximum):
    starts = {world: freeze(controller, world, maximum) for world in WORLDS}
    codes = sorted({memory for memory, _ in starts.values()})
    runs, mutations = [], []
    for world, (memory, trace) in starts.items():
        for goal in task.goals:
            command = controller[memory]["model"][goal]
            normal, ok = score(arm, world, goal, command)
            check_replay(ok, True, "unmodified runtime readout succeeds")
            runs.append({"world": world, "trace": trace, "code": memory, "goal": goal, "command": command, "outcome": normal})
            for replacement in codes:
                if replacement != memory:
                    substitute = controller[replacement]["model"][goal]
                    changed, still_correct = score(arm, world, goal, substitute)
                    mutations.append({"world": world, "goal": goal, "from": memory, "to": replacement,
                                      "command": substitute, "outcome": changed, "correct": still_correct})
        for replacement in codes:
            if replacement != memory:
                check_replay(any(not row["correct"] for row in mutations
                                 if row["world"] == world and row["to"] == replacement), True,
                             "every other code breaks some late request at this fixed world")
    return {"codes": len(codes), "runs": runs, "replacements": mutations}


def study_arm(arm, maximum, expected):
    task = task_for(arm)
    budgets, reachable = frozen_census(arm, task, maximum)
    optimal = minimum_memory(task, horizon=maximum)
    controller = optimal["controller"]
    minimum = optimal["memory"]
    replay = verify_controller(task, controller, horizon=maximum)
    lower_bounds = []
    for capacity in range(1, minimum):
        possible, tables = total_machine_exists(task, capacity, horizon=maximum)
        check_replay(possible, False, "exhaustive comparison excludes smaller update tables")
        lower_bounds.append({"states": capacity, "tables": tables})
    interventions = intervene(arm, task, controller, maximum)
    summary = {"minimum_probes": next(row["probes"] for row in budgets if row["minimum_codes"] is not None),
               "frozen_codes": budgets[-1]["minimum_codes"], "controller_states": minimum,
               "effect_required": budgets[-1]["effect_required"]}
    check_replay(summary, expected, "preregistered probe, memory and necessity minima")
    check_replay(interventions["codes"], summary["frozen_codes"], "tested readout uses the minimum frozen memory")
    return {**summary, "budgets": budgets, "feasible_partitions": reachable, "controller": controller,
            "controller_replay": replay, "lower_bounds": lower_bounds, "interventions": interventions}


def evidence(causal_path, native_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    for name, path in (("causal-attribution", causal_path), ("framework-native-attribution", native_path)):
        key = "causal_attribution_sha256" if name == "causal-attribution" else "native_attribution_sha256"
        check_replay(load(path, plan[key])["study"], name, "pinned physical evidence")
    return {"study": "attribution-memory", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "arms": {arm: study_arm(arm, plan["probe_budget"], plan["expected"][arm]) for arm in ARMS}}


def verify_attribution_memory(stored, causal_path, native_path):
    expected = read_json(canonical_json(evidence(causal_path, native_path)))
    check_replay(stored, expected, "causal attribution and task-dependent memory evidence")
    return len(expected["arms"])

"""Independently audit passive formation and replay exact timing witnesses."""

from collections import Counter
from hashlib import sha256
from itertools import combinations, cycle, islice, product
from pathlib import Path

from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .task_discovery import ReceiptModel, labeled_tables
from .task_discovery_study import BINARY, verify_model
from .task_live import bounded_family, compile_family
from .task_passive import CommandSchedule, analyze_passive, backward_reachable, observe_passively, reverse_edges
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "task-passive.json"


def fair_core(graph, required):
    """Peel states that cannot keep reaching every recurring edge inside the set."""
    reverse, active = reverse_edges(graph), set(graph)
    checks = sorted(required) if required else [None]
    while active:
        remaining = active.copy()
        for label in checks:
            sources = {node for node in active if any(after in active and (label is None or label == command)
                                                      for command, after in graph[node])}
            remaining &= backward_reachable(reverse, sources, active)
        if remaining == active:
            break
        active = remaining
    return active


def reference_verdict(family, schedule, required):
    schedule_graph = schedule.graph()
    live = fair_core(schedule_graph, required)
    if schedule.start not in live:
        return "no_fair_run", None
    pending = [(left, right, schedule.start) for left, right in combinations(sorted(family.starts), 2)]
    visited, graph = set(pending), {}
    for state in pending:
        left, right, node = state
        edges = []
        for i, next_node in schedule_graph[node]:
            outputs = [family.transitions[body][i] for body in (left, right)]
            if next_node not in live or outputs[0][0] != outputs[1][0] or outputs[0][1] == outputs[1][1]:
                continue
            states = sorted(output[1] for output in outputs)
            after = (*states, next_node)
            edges.append((i, after))
            if after not in visited:
                visited.add(after)
                pending.append(after)
        graph[state] = edges
    if fair_core(graph, required):
        return "fair_ambiguity", None
    if fair_core(graph, set()):
        return "eventual_unbounded", None
    depth, active = 0, set(graph)
    while active:
        depth += 1
        active = {state for state in active if any(after in active for _, after in graph[state])}
    return "bounded", depth


def walk_schedule(schedule, node, word):
    for command in word:
        node = schedule.transitions[node][command]
        check_replay(node is not None, True, "witness follows a legal ambient schedule")
    return node


def walk_pair(family, schedule, root, word):
    left, right, node = root
    for command in word:
        node = walk_schedule(schedule, node, (command,))
        first, left = family.transitions[left][command]
        second, right = family.transitions[right][command]
        check_replay(first, second, "witness states receive identical receipts")
        check_replay(left != right, True, "witness states stay behaviorally distinct")
    return (*sorted((left, right)), node)


def verify_witness(family, schedule, required, verdict):
    witness = verdict["witness"]
    if witness is None:
        check_replay(verdict["status"] == "no_fair_run" or verdict["deadline"] == 0, True, "missing witness is justified")
        return
    left, right, start = witness["root"]
    check_replay(start == schedule.start and left < right and {left, right} <= family.starts, True, "initial witness pair")
    end = walk_pair(family, schedule, witness["root"], witness["prefix"])
    if verdict["status"] == "bounded":
        check_replay(end, witness["end"], "longest ambiguous prefix endpoint")
        check_replay(len(witness["prefix"]) + 1, verdict["deadline"], "one fewer command still leaves ambiguity")
        check_replay(end[2] in fair_core(schedule.graph(), required), True, "maximum-delay prefix has a fair continuation")
        return
    check_replay(end, witness["anchor"], "witness reaches the claimed cycle")
    check_replay(bool(witness["loop"]), True, "cycle has a command")
    check_replay(walk_pair(family, schedule, end, witness["loop"]), end, "ambiguity repeats indefinitely")
    if verdict["status"] == "fair_ambiguity":
        check_replay(required <= set(witness["loop"]), True, "repeating ambiguity meets every fairness requirement")
    else:
        extension = witness["fair_extension"]
        check_replay(extension["root"], end[2], "delay can exit into a fair schedule")
        anchor = walk_schedule(schedule, end[2], extension["prefix"])
        check_replay(anchor, extension["anchor"], "fair continuation anchor")
        check_replay(bool(extension["loop"]) and required <= set(extension["loop"]), True, "extension is fair")
        check_replay(walk_schedule(schedule, anchor, extension["loop"]), anchor, "extension can continue forever")


def checked(family, schedule, recurring):
    verdict = analyze_passive(family, schedule, recurring)
    required = {schedule.commands.index(command) for command in recurring}
    check_replay((verdict["status"], verdict["deadline"]), reference_verdict(family, schedule, required),
                 "independent fairness and exact deadline check")
    verify_witness(family, schedule, required, verdict)
    return verdict


def periodic_schedule(word):
    rows = tuple(tuple((i + 1) % len(word) if action == command else None for action in BINARY)
                 for i, command in enumerate(word))
    return CommandSchedule(BINARY, rows)


def verify_periodic_physical_runs(family, schedule, word, deadline):
    worst = 0
    for size in (1, 2):
        for table in labeled_tables(len(BINARY), range(2), size):
            body = ReceiptModel(BINARY, table)
            state = 0

            def ambient():
                nonlocal state
                for command in islice(cycle(word), deadline):
                    receipt, state = body.transitions[state][BINARY.index(command)]
                    yield command, receipt

            model, trace = observe_passively(family, schedule, ambient())
            check_replay(model is not None, True, "every physical body learns by the deadline")
            verify_model(body, model, size, physical_start=state)
            worst = max(worst, len(trace))
    check_replay(worst, deadline, "the physical corpus attains the exact deadline")


def fixture_cases(plan, source, complete_family):
    zero = (((0, 0), (0, 0)),)
    b_differs = (((0, 0), (1, 0)),)
    aa_differs = (((0, 1), (0, 0)), ((1, 1), (0, 0)))
    simple = compile_family(BINARY, (zero, b_differs))
    trap = compile_family(BINARY, (zero, aa_differs))
    unrestricted = CommandSchedule(BINARY, ((0, 0),))
    preset = source["census"]["by_physical_size"]["2"]["preset_word"]
    periodic = periodic_schedule(preset)
    cases = (
        ("bounded_deadline", simple, periodic_schedule(("a", "b")), BINARY, ("bounded", 2)),
        ("fair_unbounded", simple, unrestricted, BINARY, ("eventual_unbounded", None)),
        ("unfair_delay", simple, unrestricted, (), ("fair_ambiguity", None)),
        ("fair_alternation_trap", trap, unrestricted, BINARY, ("fair_ambiguity", None)),
        ("impossible_fairness", simple, CommandSchedule(BINARY, ((0, None),)), BINARY, ("no_fair_run", None)),
        ("dead_branch_excluded", simple, CommandSchedule(BINARY, ((1, 2), (1, None), (2, 2))), BINARY, ("bounded", 1)),
        ("periodic_preset", complete_family, periodic, BINARY, None),
        ("already_known", compile_family(BINARY, (zero,)), unrestricted, BINARY, ("bounded", 0)),
    )
    fixtures = {}
    for name, family, schedule, recurring, expected in cases:
        result = checked(family, schedule, recurring)
        if expected is not None:
            check_replay((result["status"], result["deadline"]), expected, f"declared contrast {name}")
        else:
            check_replay(result["status"] == "bounded" and result["deadline"] <= len(preset), True,
                         "prior preset commands now arrive from the environment")
            verify_periodic_physical_runs(family, schedule, preset, result["deadline"])
        fixtures[name] = {"schedule": schedule.transitions, "recurring": recurring, **result}
    check_replay(list(fixtures), plan["fixtures"], "preregistered fairness contrasts")
    return fixtures


def census(plan, family):
    grid, unrestricted, fair = EvidenceDigest(), Counter(), Counter()
    fair_deadlines = Counter()
    for size in plan["scheduler_sizes"]:
        for cells in product((None, *range(size)), repeat=len(BINARY) * size):
            table = tuple(cells[i:i + len(BINARY)] for i in range(0, len(cells), len(BINARY)))
            schedule = CommandSchedule(BINARY, table)
            free = checked(family, schedule, ())
            both = checked(family, schedule, BINARY)
            unrestricted[free["status"]] += 1
            fair[both["status"]] += 1
            if both["status"] == "bounded":
                fair_deadlines[both["deadline"]] += 1
            grid.record([size, table, free, both])
    check_replay(grid.count, plan["scheduler_tables"], "all labeled ambient schedules")
    return {**grid.summary(), "any_infinite_schedule": dict(unrestricted), "both_commands_recur": dict(fair),
            "fair_deadlines": dict(fair_deadlines)}


def evidence(live_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(live_path, plan["task_live_sha256"])
    check_replay(source["study"], "task-live", "pinned continuous learning baseline")
    family = bounded_family(BINARY, range(2), 2)
    return {"study": "task-passive", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "task_live_sha256": plan["task_live_sha256"], "commands": BINARY,
            "initial_behavior_classes": len(family.starts), "fixtures": fixture_cases(plan, source, family),
            "census": census(plan, family)}


def verify_task_passive(stored, live_path):
    expected = read_json(canonical_json(evidence(live_path)))
    check_replay(stored, expected, "passive formation, fairness and timing evidence")
    return expected["census"]["cases"]

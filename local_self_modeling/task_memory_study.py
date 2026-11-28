"""Audit minimal local memory on representative tasks and the prior finite census."""

from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

from .diagnosis import Experiment
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .task_formation import Task, synthesize, verify_certificate
from .task_formation_study import BITS, MAPS, binary_task, describe, examples, latch_task, replay
from .task_memory import minimum_memory, synthesize_bounded
from .task_memory_reference import total_machine_exists, verify_controller
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "task-memory.json"


def probe_chain(*, fast):
    actions = ("prepare", "confirm", "tick") if fast else ("tick",)
    chain = ("start", "tick1", "tick2", "tick3", "ready")
    names = (*chain, "failed", "prepared") if fast else (*chain, "failed")
    ticking = dict(zip(chain, chain[1:]))
    rows = {}
    for state in names:
        destinations = {"tick": ticking.get(state, "failed")}
        if fast:
            destinations["prepare"] = "prepared" if state == "start" else "failed"
            destinations["confirm"] = "ready" if state == "prepared" else "failed"
        rows[state] = tuple((int(destinations[action] == "ready"), destinations[action]) for action in actions)
    plant = Experiment(actions, frozenset({"start"}), {state: state for state in names}, rows)
    return Task(plant, ("go",), ("finish",), {state: ("go" if state == "ready" else None,) for state in names})


def shared_history():
    names, labels, moves, effects = set(), {}, {}, {}
    for a, b in product(BITS, repeat=2):
        start, seen, locked = (f"{a}{b}:{stage}" for stage in ("start", "seen", "locked"))
        names.add(start)
        labels.update(dict.fromkeys((start, seen, locked), f"{a}{b}"))
        effects.update(dict.fromkeys((start, seen, locked), b))
        moves[start] = (a, seen), (0, locked)
        moves[seen] = (0, locked), (b, locked)
        moves[locked] = ((0, locked),) * 2
    return binary_task(Experiment(("branch", "resolve"), frozenset(names), labels, moves), effects)


def shared_readout():
    transitions = {"a": ((0, "a:done"),), "b": ((1, "b:done"),),
                   "a:done": ((0, "a:done"),), "b:done": ((0, "b:done"),)}
    plant = Experiment(("sense",), frozenset({"a", "b"}), {name: name for name in transitions}, transitions)
    outcomes = {"a": (None,) * 3, "b": (None,) * 3, "a:done": ("go", "go", None), "b:done": (None, "go", "go")}
    return Task(plant, ("go",), ("left", "middle", "right"), outcomes)


def memory_examples():
    prior = dict(examples())
    for name in ("hidden_twins", "partial_identification", "adaptive_only"):
        yield name, prior[name]
    yield "shared_history", shared_history()
    yield "shared_readout", shared_readout()
    yield "repeated_probe", probe_chain(fast=False)
    yield "tradeoff", probe_chain(fast=True)
    yield "pairwise_trap", prior["pairwise_trap"]


def audited_lower_bounds(task, size, start=1, horizon=None):
    counts = []
    for smaller in range(start, size):
        possible, checked = total_machine_exists(task, smaller, horizon)
        check_replay(possible, False, "independent exhaustive memory lower bound")
        counts.append([smaller, checked])
    return counts


def minimum_deadline(task, memory, first, last):
    while first < last:
        mid = (first + last) // 2
        controller, _ = synthesize_bounded(task, memory, mid)
        if controller is None:
            first = mid + 1
        else:
            last = mid
    controller, _ = synthesize_bounded(task, memory, first)
    verify_controller(task, controller, first)
    return controller, first


def case(task, formation):
    verify_certificate(task, formation)
    rank = formation["initial_rank"]
    if rank is None:
        return {"formation_rank": None, "memory": None, "fast_memory": None}
    least = minimum_memory(task, formation=formation)
    quick = minimum_memory(task, rank, formation=formation)
    memory, fast_memory = least["memory"], quick["memory"]
    slow_proof = verify_controller(task, least["controller"])
    fast_proof = verify_controller(task, quick["controller"], rank)
    check_replay(fast_proof["worst_probes"], rank, "fastest controller reaches the proven probe bound")
    slow_lower = audited_lower_bounds(task, memory)
    fast_lower = audited_lower_bounds(task, fast_memory, start=memory, horizon=rank)

    if memory == fast_memory:
        best = quick["controller"]
        best_depth = rank
        deadline_checks = 0
    else:
        best, best_depth = minimum_deadline(task, memory, rank + 1, slow_proof["worst_probes"])
        possible, deadline_checks = total_machine_exists(task, memory, best_depth - 1)
        check_replay(possible, False, "minimum latency at the smaller memory size")

    optimal = verify_controller(task, best, best_depth)
    check_replay(optimal["used_memory"], memory, "all declared minimal states are used")
    check_replay(optimal["worst_probes"], best_depth, "minimum-memory witness attains its probe bound")
    check_replay(fast_proof["used_memory"], fast_memory, "all fastest controller states are used")
    beliefs = {tuple(sorted(task.plant.initial))}
    for run in replay(task, formation):
        beliefs.update(tuple(after) for _, _, after in run["trace"])
    return {"formation_rank": rank, "belief_policy_states": len(beliefs),
            "memory": memory, "fast_memory": fast_memory, "best_probes_at_minimum_memory": best_depth,
            "minimal": {"controller": best, "product": optimal, "search": least["search"]},
            "fastest": {**quick, "product": fast_proof},
            "lower_bounds": {"memory": slow_lower, "fast_at_rank": fast_lower, "deadline": deadline_checks}}


def fixtures(plan):
    expected = {"hidden_twins": (0, 1, 1, 0), "partial_identification": (1, 3, 3, 1),
                "adaptive_only": (2, 5, 5, 2), "shared_history": (2, 4, 4, 2),
                "shared_readout": (1, 2, 2, 1), "repeated_probe": (4, 2, 2, 4),
                "tradeoff": (2, 2, 3, 4), "pairwise_trap": (None, None, None, None)}
    output = {}
    for name, task in memory_examples():
        formation = synthesize(task)
        entry = case(task, formation)
        keys = "formation_rank", "memory", "fast_memory", "best_probes_at_minimum_memory"
        check_replay(tuple(entry.get(key) for key in keys), expected[name], f"preregistered fixture {name}")
        output[name] = {"plant": describe(task), "formation": formation, **entry}
    check_replay(list(output), plan["fixtures"], "preregistered finite-memory fixtures")
    check_replay(output["shared_readout"]["minimal"]["controller"][1]["model"], {"go": "middle"},
                 "shared stop uses a compatible command across distinct local readouts")
    return output


def census(plan):
    worlds = tuple(product(BITS, MAPS, MAPS, BITS))
    grid = EvidenceDigest()
    memory, fast, combinations = Counter(), Counter(), Counter()
    winning = reduced = tradeoffs = total_tables = 0
    for pair in product(worlds, repeat=2):
        task = latch_task(pair)
        formation = synthesize(task)
        entry = case(task, formation)
        grid.record([pair, entry])
        if entry["memory"] is None:
            continue
        winning += 1
        memory[str(entry["memory"])] += 1
        fast[str(entry["fast_memory"])] += 1
        combinations[f"{entry['formation_rank']},{entry['memory']},{entry['fast_memory']}"] += 1
        reduced += entry["fast_memory"] < entry["belief_policy_states"]
        tradeoffs += entry["memory"] < entry["fast_memory"]
        proofs = entry["lower_bounds"]
        total_tables += sum(count for _, count in (*proofs["memory"], *proofs["fast_at_rank"])) + proofs["deadline"]
    check_replay(grid.count, plan["finite_plant_cases"], "all prior finite plants")
    check_replay(winning, plan["winning_plant_cases"], "all plants with a prior winning policy")
    return {**grid.summary(), "winning": winning, "minimum_memory": dict(memory), "fastest_memory": dict(fast),
            "rank_and_memory": dict(combinations), "fewer_than_belief_states": reduced,
            "speed_memory_tradeoffs": tradeoffs, "total_tables_checked": total_tables}


def evidence(formation_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(formation_path, plan["task_formation_sha256"])
    check_replay(source["study"], "task-formation", "prior task-formation study")
    check_replay(source["census"]["cases"], plan["finite_plant_cases"], "prior finite plant scope")
    check_replay(source["census"]["totals"]["late_formation"], plan["winning_plant_cases"], "prior winning count")
    return {"study": "task-memory", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "task_formation_sha256": plan["task_formation_sha256"], "fixtures": fixtures(plan), "census": census(plan)}


def verify_task_memory(stored, formation_path):
    expected = read_json(canonical_json(evidence(formation_path)))
    check_replay(stored, expected, "minimal memory and probe budget evidence")
    return expected["census"]["winning"]

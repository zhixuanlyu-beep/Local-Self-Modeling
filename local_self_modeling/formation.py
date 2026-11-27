"""Exhaustive local memory synthesis and finite diagnosis evidence."""

from itertools import product
from typing import Any, TypeAlias

from .diagnosis import Experiment, Transition, diagnose
from .evidence import check_replay
from .model import BITS, LAWS, Law, Plant, choose_action, predict


Table: TypeAlias = tuple[int, ...]
WIRINGS = {"direct": (0,), "double_inversion": (1, 1)}


def settle(table: Table, memory: int, signal: int) -> int:
    return table[2 * memory + signal]


def terminal_states(table: Table) -> tuple[int, ...]:
    return tuple(settle(table, settle(table, 0, first), second) for first, second in LAWS)


def search_local_memory() -> tuple[list[dict[str, int]], Table]:
    census = []
    first_solution = None
    for states in range(1, len(LAWS) + 1):
        examined = successful = 0
        for table in product(range(states), repeat=2 * states):
            examined += 1
            if len(set(terminal_states(table))) == len(LAWS):
                successful += 1
                if first_solution is None:
                    first_solution = table
        census.append({"states": states, "tables": examined, "predictive_tables": successful})
    if first_solution is None:
        raise AssertionError("the finite scope should contain a solution")
    return census, first_solution


def assess_memory(table: Table, *, intervene: bool = False) -> list[dict[str, Any]]:
    terminals = terminal_states(table)
    decoder = dict(zip(terminals, LAWS))
    cases = []
    for law in LAWS:
        for initial_state in BITS:
            plant = Plant(law, initial_state)
            memory = 0
            trace = []
            observations = set()
            for action in BITS:
                plant = plant.operate(action, expose_observation=True)
                state, _, successor = plant.observation_out
                observations.add((state, action))
                signal = state ^ successor
                memory = settle(table, memory, signal)
                trace.append({"action": action, "signal": signal, "memory": memory})

            model = decoder[memory]
            held_out = [
                {
                    "state": state,
                    "action": action,
                    "prediction": predict((model,), state, action),
                    "actual": Plant(law, state).operate(action, expose_observation=False).state,
                }
                for state in BITS
                for action in BITS
                if (state, action) not in observations
            ]
            control_memory = memory
            if intervene:
                control_memory = terminals[LAWS.index((model[1], model[0]))]
            chosen = choose_action((decoder[control_memory],))
            final = plant.operate(chosen, expose_observation=False).state
            cases.append({
                "law": list(law),
                "initial_state": initial_state,
                "training": trace,
                "held_out": held_out,
                "control_memory": control_memory,
                "action": chosen,
                "before": plant.state,
                "after": final,
            })
    return cases


def adaptive_branching() -> Experiment:
    actions = ("branch", "left", "right")
    labels = {}
    transitions: dict[str, tuple[Transition, ...]] = {}
    initial = set()
    for first, second in LAWS:
        label = f"{first}{second}"
        start, probe, locked = (f"{label}:{phase}" for phase in ("start", "probe", "locked"))
        labels.update(dict.fromkeys((start, probe, locked), label))
        initial.add(start)
        transitions[start] = ((first, probe), (0, locked), (0, locked))
        transitions[probe] = ((0, locked), (second if first == 0 else 0, locked),
                              (second if first == 1 else 0, locked))
        transitions[locked] = ((0, locked),) * len(actions)
    return Experiment(actions, frozenset(initial), labels, transitions)


def irreversible_probes() -> Experiment:
    # Any two worlds can be separated from a fresh start, but one probe irreversibly locks the plant.
    return Experiment(
        ("left", "right"), frozenset({"a", "b", "c"}),
        {"a": "a", "b": "b", "c": "c", "a:locked": "a", "b:locked": "b", "c:locked": "c"},
        {"a": ((0, "a:locked"), (0, "a:locked")),
         "b": ((0, "b:locked"), (1, "b:locked")),
         "c": ((1, "c:locked"), (0, "c:locked")),
         **{f"{world}:locked": ((0, f"{world}:locked"),) * 2 for world in "abc"}},
    )


def hidden_twins(*, structural_target: bool) -> Experiment:
    labels = {world: world if structural_target else "identity_response" for world in WIRINGS}
    return Experiment(
        ("read_zero", "read_one"),
        frozenset(labels),
        labels,
        {
            world: tuple((bit ^ (sum(gates) % 2), world) for bit in BITS)
            for world, gates in WIRINGS.items()
        },
    )


def generate_formation_report() -> dict[str, Any]:
    census, table = search_local_memory()
    irreversible = irreversible_probes()
    pairs = {
        f"{left},{right}": diagnose(Experiment(irreversible.actions, frozenset({left, right}),
                                             irreversible.labels, irreversible.transitions))
        for left, right in (("a", "b"), ("a", "c"), ("b", "c"))
    }
    return {
        "schema_version": 1,
        "study": "formation",
        "memory": {
            "census": census,
            "selected_table": list(table),
            "terminal_states": list(terminal_states(table)),
            "intact": assess_memory(table),
            "swapped": assess_memory(table, intervene=True),
        },
        "diagnosis": {
            "adaptive_branching": diagnose(adaptive_branching()),
            "irreversible_probes": diagnose(irreversible),
            "irreversible_pairs": pairs,
            "hidden_wirings": {world: list(gates) for world, gates in WIRINGS.items()},
            "hidden_twins_structure": diagnose(hidden_twins(structural_target=True)),
            "hidden_twins_behavior": diagnose(hidden_twins(structural_target=False)),
        },
    }


def verify_formation_report(report: Any) -> int:
    expected = generate_formation_report()
    check_replay(report, expected, "formation report")
    return sum(entry["tables"] for entry in expected["memory"]["census"])

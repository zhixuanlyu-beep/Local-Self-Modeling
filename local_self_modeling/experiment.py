"""The fixed finite matrix and its external measurements."""

from dataclasses import replace
from typing import Any, Iterator

from .model import (
    BITS,
    LAWS,
    PHASES,
    TICKS_PER_ROUND,
    TOTAL_TICKS,
    TRAINING_TICKS,
    Law,
    Machine,
    Plant,
    Protocol,
    predict,
)


SCHEMA_VERSION = 1
DEFAULT_PROTOCOL = Protocol()
PROTOCOLS = {
    "full": DEFAULT_PROTOCOL,
    "passive": replace(DEFAULT_PROTOCOL, probes=(0, 0)),
    "no_observation": replace(DEFAULT_PROTOCOL, expose_observation=False),
    "no_memory": replace(DEFAULT_PROTOCOL, retain_candidates=False),
    "no_feedback": replace(DEFAULT_PROTOCOL, use_feedback=False),
    "swapped_model": DEFAULT_PROTOCOL,
}


def case_matrix() -> Iterator[tuple[str, Law, int]]:
    for scenario in PROTOCOLS:
        for law in LAWS:
            for initial_state in BITS:
                yield scenario, law, initial_state


def snapshot(machine: Machine) -> dict[str, Any]:
    round_index, phase_index = divmod(machine.elapsed_ticks - 1, TICKS_PER_ROUND)
    observation = machine.plant.observation_out
    return {
        "tick": machine.elapsed_ticks,
        "round": round_index + 1,
        "phase": PHASES[phase_index],
        "controller_action_out": machine.controller_action_out,
        "memory_action_out": machine.memory_action_out,
        "plant_observation_out": list(observation) if observation is not None else None,
        "plant_state": machine.plant.state,
        "candidates": [list(law) for law in machine.candidates],
    }


def run_case(scenario: str, law: Law, initial_state: int) -> dict[str, Any]:
    protocol = PROTOCOLS[scenario]
    machine = Machine(Plant(law, initial_state))
    trace = []
    seen = set()
    for _ in range(TRAINING_TICKS):
        machine = machine.step(protocol)
        trace.append(snapshot(machine))
        observation = machine.plant.observation_out
        if observation is not None:
            state, action, _ = observation
            seen.add((state, action))

    learned_candidates = machine.candidates
    predictions = [
        {
            "state": state,
            "action": action,
            "held_out": (state, action) not in seen,
            "predicted_state": predict(learned_candidates, state, action),
            "expected_state": state ^ law[action],
        }
        for state in BITS
        for action in BITS
    ]

    if scenario == "swapped_model":
        ((first, second),) = learned_candidates
        machine = replace(machine, candidates=((second, first),))

    before = machine.plant.state
    control_candidates = machine.candidates
    for _ in range(TRAINING_TICKS, TOTAL_TICKS):
        machine = machine.step(protocol)
        trace.append(snapshot(machine))

    after = machine.plant.state
    return {
        "scenario": scenario,
        "law": list(law),
        "initial_state": initial_state,
        "initial_candidates": [list(candidate) for candidate in LAWS],
        "trace": trace,
        "learned_candidates": [list(candidate) for candidate in learned_candidates],
        "predictions": predictions,
        "control_candidates": [list(candidate) for candidate in control_candidates],
        "control": {
            "action": trace[TRAINING_TICKS]["controller_action_out"],
            "before": before,
            "after": after,
            "flipped": before != after,
            "reachable": 1 in law,
        },
    }


def summarize(cases: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    summary = {}
    for scenario in PROTOCOLS:
        group = [case for case in cases if case["scenario"] == scenario]
        held_out = [
            row for case in group for row in case["predictions"] if row["held_out"]
        ]
        summary[scenario] = {
            "cases": len(group),
            "exact_models": sum(case["learned_candidates"] == [case["law"]] for case in group),
            "held_out_queries": len(held_out),
            "held_out_correct": sum(row["predicted_state"] == row["expected_state"] for row in held_out),
            "held_out_ambiguous": sum(row["predicted_state"] is None for row in held_out),
            "reachable_flips": sum(case["control"]["reachable"] for case in group),
            "actual_flips": sum(case["control"]["flipped"] for case in group),
            "single_action_flips": sum(
                case["control"]["flipped"] for case in group if sum(case["law"]) == 1
            ),
        }
    return summary


def generate_report() -> dict[str, Any]:
    cases = [run_case(*arguments) for arguments in case_matrix()]
    return {"schema_version": SCHEMA_VERSION, "cases": cases, "summary": summarize(cases)}

"""A synchronous plant–memory–controller system with explicit message ports."""

from dataclasses import dataclass, replace
from typing import TypeAlias


Law: TypeAlias = tuple[int, int]
Observation: TypeAlias = tuple[int, int, int]
Candidates: TypeAlias = tuple[Law, ...]

BITS = (0, 1)
LAWS: Candidates = ((0, 0), (0, 1), (1, 0), (1, 1))
PROBE_ROUNDS = 2
PHASES = ("issue", "relay", "operate", "settle")
TICKS_PER_ROUND = len(PHASES)
TRAINING_TICKS = PROBE_ROUNDS * TICKS_PER_ROUND
TOTAL_TICKS = TRAINING_TICKS + TICKS_PER_ROUND


@dataclass(frozen=True)
class Protocol:
    probes: tuple[int, int] = (0, 1)
    expose_observation: bool = True
    retain_candidates: bool = True
    use_feedback: bool = True


@dataclass(frozen=True)
class Plant:
    law: Law
    state: int
    observation_out: Observation | None = None

    def operate(self, action: int, expose_observation: bool) -> "Plant":
        next_state = self.state ^ self.law[action]
        observation = (self.state, action, next_state) if expose_observation else None
        return replace(self, state=next_state, observation_out=observation)


def refine(candidates: Candidates, observation: Observation) -> Candidates:
    state, action, next_state = observation
    return tuple(law for law in candidates if (state ^ law[action]) == next_state)


def predict(candidates: Candidates, state: int, action: int) -> int | None:
    predictions = {state ^ law[action] for law in candidates}
    return predictions.pop() if len(predictions) == 1 else None


def choose_action(candidates: Candidates) -> int:
    # In this family, a prediction of 1 from state 0 means a guaranteed flip.
    return next((action for action in BITS if predict(candidates, 0, action) == 1), 0)


@dataclass(frozen=True)
class Machine:
    plant: Plant
    candidates: Candidates = LAWS
    controller_action_out: int | None = None
    memory_action_out: int | None = None
    elapsed_ticks: int = 0

    def step(self, protocol: Protocol) -> "Machine":
        if self.elapsed_ticks >= TOTAL_TICKS:
            raise ValueError("the machine has completed its control round")

        round_index, phase_index = divmod(self.elapsed_ticks, TICKS_PER_ROUND)
        next_tick = self.elapsed_ticks + 1
        phase = PHASES[phase_index]

        if phase == "issue":
            action = 0
            if round_index < PROBE_ROUNDS:
                action = protocol.probes[round_index]
            elif protocol.use_feedback:
                action = choose_action(self.candidates)
            return replace(self, controller_action_out=action, elapsed_ticks=next_tick)

        if phase == "relay":
            return replace(
                self, memory_action_out=self.controller_action_out, elapsed_ticks=next_tick
            )

        if phase == "operate":
            if self.memory_action_out is None:
                raise ValueError("the plant has no action on its input port")
            plant = self.plant.operate(self.memory_action_out, protocol.expose_observation)
            return replace(self, plant=plant, elapsed_ticks=next_tick)

        candidates = self.candidates
        observation = self.plant.observation_out
        if round_index < PROBE_ROUNDS and protocol.retain_candidates and observation is not None:
            candidates = refine(candidates, observation)

        return replace(
            self,
            plant=replace(self.plant, observation_out=None),
            candidates=candidates,
            controller_action_out=None,
            memory_action_out=None,
            elapsed_ticks=next_tick,
        )

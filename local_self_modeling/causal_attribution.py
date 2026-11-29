"""Infer an actuator's causal effect from mixed body-environment receipts."""

from itertools import product

from .evidence import EvidenceError
from .research_closure import FiniteBody, belief_game, reach


REGIMES = ("free", "held", "anchored")
COMMANDS = ("probe_0", "probe_1")
BINARY = (0, 1)


def state_name(effect, environment, remaining):
    return f"b{effect}e{environment}h{remaining}"


def attribution_body(regime):
    """Represent a two-receipt hold or a one-receipt anchor as an entry condition."""
    if regime not in REGIMES:
        raise ValueError(f"unknown intervention regime: {regime}")
    answers, transitions = {}, {}
    for effect, environment, remaining in product(BINARY, BINARY, range(3)):
        state = state_name(effect, environment, remaining)
        answers[state] = str(effect)
        next_environments = (environment,) if remaining == 2 else BINARY
        transitions[state] = tuple(
            tuple((environment ^ (effect & command), state_name(effect, after, max(remaining - 1, 0)))
                  for after in next_environments)
            for command in BINARY
        )
    entry_environments = (0,) if regime == "anchored" else BINARY
    initial = frozenset(state_name(effect, environment, 2 if regime == "held" else 0)
                        for effect, environment in product(BINARY, entry_environments))
    return FiniteBody(COMMANDS, initial, answers, transitions)


def identify(body, measure):
    """Return a guaranteed effect and its trace, or abstain if no policy can guarantee it."""
    graph, known, _ = belief_game(body)
    policy = reach(graph, known)
    belief = body.initial
    if belief not in policy:
        return None, ()

    trace = []
    while (command := policy[belief]) is not None:
        receipt = measure(command)
        branches = body.observation(belief, command)
        if type(receipt) is not int or receipt not in branches:
            raise EvidenceError("measurement contradicts the declared intervention")
        belief = branches[receipt]
        trace.append((command, receipt))
    return body.readout(belief), tuple(trace)

"""Direct reference calculation outside the local formation process."""

from bisect import bisect_left
from itertools import product

from .evidence import EvidenceError, check_replay


CONTEXTS = tuple(product((0, 1), repeat=4))


def ports(candidate):
    socket, internal = divmod(candidate, 4096)
    wires, truth = divmod(internal, 256)
    return socket, divmod(wires, 4), truth


def course(profile, candidate, context):
    first, second, actuator, _ = context
    socket, addresses, lookup = ports(candidate)
    memory = (0, 0)
    history = []
    for phase, effect in enumerate((first, second)):
        sample = (effect if profile == "standard" else 0, 1, phase,
                  1 - effect if profile == "repaired" else 0)[socket]
        visible = (0, sample, memory[0], memory[1])
        memory = visible[addresses[0]], visible[addresses[1]]
        history.append({"sample": sample, "memory": list(memory)})
    address = int(f"{memory[0]}{memory[1]}{actuator}", 2)
    return (lookup // 2**address) % 2, history


def evaluate(profile, candidate, *, detail=False):
    rows = {}
    trace = [] if detail else None
    for index, context in enumerate(CONTEXTS):
        first, second, actuator, target = context
        effect = (first, second)[actuator]
        command = int(effect != target)
        signal, acquisition = course(profile, candidate, context)
        key = signal, target
        previous = rows.get(key)
        mismatch = previous is not None and previous[0] != command
        if trace is not None:
            trace.append({
                "context": list(context), "acquisition": acquisition, "frozen_signal": signal,
                "goal": target, "outcomes": [effect, 1 - effect],
                "intersection": 0 if mismatch else 2**command,
            })
        if mismatch:
            return {"attempt": candidate, "episodes": index + 1, "router": None,
                    "collision": [previous[1], index, signal, target]}, trace
        if previous is None:
            rows[key] = command, index
    if len(rows) != 4:
        raise EvidenceError("a successful reference candidate failed to define a total router")
    return {"attempt": candidate, "episodes": len(CONTEXTS),
            "router": [rows[key][0] for key in product((0, 1), repeat=2)], "collision": None}, trace


def all_offsets(capacity, passing):
    if not passing:
        return [[capacity, None] for _ in range(capacity)]
    identifiers = sorted(passing)
    extended = identifiers + [identifiers[0] + capacity]
    return [[extended[index] - start + 1, extended[index] % capacity]
            for start in range(capacity)
            for index in (bisect_left(identifiers, start),)]


def check_deployment(profile, entry, router):
    candidate = entry["candidate"]
    socket, addresses, lut = ports(candidate)
    sensor_names = ["primary", "acknowledgment", "pulse_phase", "physical_return"]
    memory_names = ["zero", "sample", "old_first", "old_second"]
    check_replay(entry["topology"], {
        "sensor": [sensor_names[socket], "sample"],
        "memory": [[memory_names[addresses[0]], "first"], [memory_names[addresses[1]], "second"]],
        "encoder_inputs": ["first", "second", "actuator"], "encoder_table": lut,
        "router_inputs": ["frozen_signal", "goal"],
    }, "retained topology")
    rows = []
    orientations = set()
    for context in CONTEXTS:
        effect, target = context[context[2]], context[3]
        signal, _ = course(profile, candidate, context)
        orientations.add(signal ^ effect)
        command = router[2 * signal + target]
        matched = router[2 * (1 - signal) + target]
        if command != (effect ^ target) or matched != 1 - command:
            raise EvidenceError("matched intervention or normal routing failed")
        rows.append({"context": list(context), "frozen_signal": signal, "action": command,
                     "outcome": target, "overridden_action": matched, "overridden_outcome": 1 - target})
    if len(orientations) != 1:
        raise EvidenceError("the frozen signal depends on context beyond the hidden effect")
    check_replay(entry["cases"], rows, "deployment and intervention cases")

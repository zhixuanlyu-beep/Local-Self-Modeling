"""Exhaustive tests of which information a perfect router must retain."""

from itertools import product
from math import comb

from .evidence import check_replay


CASES = tuple(product((0, 1), repeat=4))  # two body effects, actuator, target


def encoder_key(case, interface):
    return case if interface["early_target"] else case[:3]


def router_key(symbol, case, interface):
    return (symbol, case[3], case[2]) if interface["actuator_at_router"] else (symbol, case[3])


def effect(case):
    return case[case[2]]


def interface_ports(interface):
    encoder = tuple(dict.fromkeys(encoder_key(case, interface) for case in CASES))
    router = tuple(sorted({router_key(symbol, case, interface) for case in CASES
                           for symbol in range(2**interface["width"])}))
    return encoder, router


def census(interface):
    encoder, router = interface_ports(interface)
    alphabet = range(2**interface["width"])
    positions = [(encoder.index(encoder_key(case, interface)), effect(case), case[3],
                  tuple(router.index(router_key(symbol, case, interface)) for symbol in alphabet))
                 for case in CASES]
    totals = {
        "encoders": len(alphabet)**len(encoder),
        "encoder_router_pairs": len(alphabet)**len(encoder) * 2**len(router),
        "perfect_encoders": 0, "perfect_pairs": 0,
        "joint_effect_encoders": 0, "joint_effect_pairs": 0,
        "predictive_coordinate_encoders": 0, "predictive_coordinate_pairs": 0,
    }
    for encoding in product(alphabet, repeat=len(encoder)):
        constraints = {}
        for index, bit, target, destinations in positions:
            port = destinations[encoding[index]]
            action = bit ^ target
            if port in constraints and constraints[port] != action:
                break
            constraints[port] = action
        else:
            completions = 2**(len(router) - len(constraints))
            totals["perfect_encoders"] += 1
            totals["perfect_pairs"] += completions
            effects = [set() for _ in alphabet]
            for index, bit, _, _ in positions:
                effects[encoding[index]].add(bit)
            if all(len(values) <= 1 for values in effects):
                totals["joint_effect_encoders"] += 1
                totals["joint_effect_pairs"] += completions
            if any(len({(encoding[index] >> coordinate & 1) ^ bit
                        for index, bit, _, _ in positions}) == 1
                   for coordinate in range(interface["width"])):
                totals["predictive_coordinate_encoders"] += 1
                totals["predictive_coordinate_pairs"] += completions
    return totals


def counterfactuals(interface, encoding, routing):
    rows = []
    encoder, router = interface_ports(interface)
    for case in CASES:
        true_effect = effect(case)
        message = encoding[encoder.index(encoder_key(case, interface))]
        action = routing[router.index(router_key(message, case, interface))]
        changes = []
        for coordinate in range(interface["width"]):
            changed = message ^ (1 << coordinate)
            forced_action = routing[router.index(router_key(changed, case, interface))]
            changes.append({"coordinate": coordinate, "message": changed, "action": forced_action,
                            "outcome": true_effect ^ forced_action})
        rows.append({"body": list(case[:2]), "actuator": case[2], "target": case[3], "effect": true_effect,
                     "message": message, "action": action, "outcome": true_effect ^ action,
                     "overrides": changes})
    return rows


def witness(interface):
    encoder, router = interface_ports(interface)
    name = interface["name"]
    if name == "early_target_bit":
        encoding = [effect(case) ^ case[3] for case in encoder]
        routing = [symbol for symbol, _ in router]
    elif name == "late_bit_with_context":
        encoding = [effect(case) ^ case[2] for case in encoder]
        routing = [symbol ^ target ^ actuator for symbol, target, actuator in router]
    elif name == "late_isolated_pair":
        encoding = [2 * case[2] + (effect(case) ^ case[2]) for case in encoder]
        routing = [(symbol >> 1) ^ (symbol & 1) ^ target for symbol, target in router]
    else:
        encoding = [effect(case) for case in encoder]
        routing = [symbol ^ target for symbol, target in router]
    return {"encoder": encoding, "router": routing,
            "rows": counterfactuals(interface, encoding, routing)}


def surjections(size, alphabet):
    return sum((-1)**dropped * comb(alphabet, dropped) * (alphabet - dropped)**size
               for dropped in range(alphabet + 1))


def reference_census(interface):
    """Count partitions of disjoint code words by inclusion-exclusion."""
    capacity = 2**interface["width"]
    groups = 2 if interface["early_target"] or interface["actuator_at_router"] else 1
    samples = 2 if interface["actuator_at_router"] else 4
    goals_per_group = 1 if interface["early_target"] else 2
    perfect_encoders = perfect_pairs = 0
    for left in range(1, capacity):
        for right in range(1, capacity - left + 1):
            encoders = (comb(capacity, left) * comb(capacity - left, right)
                        * surjections(samples, left) * surjections(samples, right))
            perfect_encoders += encoders
            perfect_pairs += encoders * 2**(goals_per_group * (capacity - left - right))
    totals = {
        "encoders": capacity**(2 * samples * groups),
        "encoder_router_pairs": capacity**(2 * samples * groups) * 2**(capacity * goals_per_group * groups),
        "perfect_encoders": perfect_encoders**groups,
        "perfect_pairs": perfect_pairs**groups,
    }
    if groups == 2:
        joint_encoders = joint_pairs = 2  # the two public contexts must agree on polarity
    else:
        joint_encoders, joint_pairs = totals["perfect_encoders"], totals["perfect_pairs"]
    if capacity == 4:
        # A fixed coordinate and polarity leave two code words available per effect.
        both = sum(comb(2, size) * surjections(samples, size) for size in (1, 2))
        free_router = sum(comb(2, size) * surjections(samples, size) * 4**(2 - size)
                          for size in (1, 2))
        # Both coordinates predict only when the two used words are opposite corners.
        coordinate_encoders, coordinate_pairs = 4 * both**2 - 4, 4 * free_router**2 - 4 * 4**2
    else:
        coordinate_encoders, coordinate_pairs = joint_encoders, joint_pairs
    return {**totals, "joint_effect_encoders": joint_encoders, "joint_effect_pairs": joint_pairs,
            "predictive_coordinate_encoders": coordinate_encoders,
            "predictive_coordinate_pairs": coordinate_pairs}


def check_witness(interface, stored):
    # Derive the printed truth table directly from input and router addresses.
    check_replay(stored, witness(interface), "interface witness")
    rows = stored["rows"]
    check_replay([row["outcome"] for row in rows], [row["target"] for row in rows],
                 "witness physical outcomes")
    sounds = {}
    for row in rows:
        sounds.setdefault(row["message"], set()).add(row["effect"])
        for changed in row["overrides"]:
            check_replay(changed["outcome"], 1 - row["target"], "matched bit intervention")
    joint = all(len(values) == 1 for values in sounds.values())
    coordinates = [
        index for index in range(interface["width"])
        if len({(row["message"] >> index & 1) ^ row["effect"] for row in rows}) == 1
    ]
    check_replay(joint, interface["name"] in ("late_isolated_bit", "late_isolated_pair"),
                 "joint effect prediction")
    check_replay(coordinates, [0] if interface["name"] == "late_isolated_bit" else [],
                 "single-coordinate prediction")

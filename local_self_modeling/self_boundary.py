"""Identify the action-coupled component by transcript equivalence."""

from collections import defaultdict
from itertools import permutations, product

from .evidence import check_replay
from .joint_emergence import protocol

ROLES = tuple(permutations(range(3)))
VECTORS = tuple(product((0, 1), repeat=3))
UNTOGGLED = -1
PASSIVE = ((UNTOGGLED, 0),)
ACTIVE = ((UNTOGGLED, 0), (UNTOGGLED, 1))
REPEAT = (*ACTIVE, *ACTIVE)
INTERVENE = (*ACTIVE, *product(range(3), (0, 1)))
PROBES = {"passive": PASSIVE, "active": ACTIVE, "repeat": REPEAT,
          "component_intervention": INTERVENE, "shared_change": INTERVENE}


def receipt(roles, bits, shared, toggle, command):
    changed = list(bits)
    if toggle != UNTOGGLED:
        changed[toggle] ^= 1
    gain, environment, conversion = [changed[index] for index in roles]
    return (gain & command) ^ environment ^ conversion ^ (shared & command)


def worlds(contract):
    return product(ROLES, VECTORS, range(2 if contract == "shared_change" else 1))


def profile(contract):
    classes = defaultdict(list)
    for roles, bits, shared in worlds(contract):
        history = tuple(receipt(roles, bits, shared, toggle, command) for toggle, command in PROBES[contract])
        classes[history].append((roles, bits, shared))
    return selected(classes)


def selected(classes):
    rows = []
    for history, aliases in sorted(classes.items()):
        actions = sorted({roles[0] for roles, _, _ in aliases})
        gains = sorted({bits[roles[0]] for roles, bits, _ in aliases})
        influence = sorted({bits[roles[0]] ^ shared for roles, bits, shared in aliases})
        roles = [sorted({role[position] for role, _, _ in aliases}) for position in range(3)]
        witness = None
        for first in aliases:
            for second in aliases:
                if first[1][first[0][0]] != second[1][second[0][0]]:
                    witness = [[list(order), list(bits), shared] for order, bits, shared in (first, second)]
                    break
            if witness:
                break
        rows.append({"history": list(history), "worlds": len(aliases), "action_components": actions,
                     "component_roles": roles, "true_effect": gains, "accessible_effect": influence,
                     "gain_alias": witness})
    return rows


def reference(contract):
    # Interventions have disjoint effects in a zero/one command comparison.
    classes = defaultdict(list)
    for permutation, vector, nuisance in worlds(contract):
        action, background, observer = permutation
        response = []
        for intervention, query in PROBES[contract]:
            offset = (vector[background] + vector[observer] + int(intervention in (background, observer))) % 2
            change = (vector[action] + nuisance + int(intervention == action)) % 2
            response.append((offset + query * change) % 2)
        classes[tuple(response)].append((permutation, vector, nuisance))
    return selected(classes)


def evidence():
    report = protocol("self-boundary")
    report["profiles"] = {name: profile(name) for name in PROBES}
    return report


def verify(report):
    expected = protocol("self-boundary")
    expected["profiles"] = {name: reference(name) for name in PROBES}
    check_replay(report, expected, "anonymous causal equivalence classes")
    return sum(sum(row["worlds"] for row in rows) for rows in report["profiles"].values())

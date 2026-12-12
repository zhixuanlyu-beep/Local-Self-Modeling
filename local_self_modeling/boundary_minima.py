"""Fixed-menu identifiability and pairwise separation certificates."""

from itertools import combinations, permutations, product

from .evidence import check_replay
from .joint_emergence import protocol
from .self_boundary import INTERVENE, receipt, worlds

STUDY = "boundary-minima"
TARGETS = ("action", "physical", "accessible", "background", "observer", "action_and_accessible")
FAMILIES = ("component_intervention", "shared_change")


def census(family):
    population = list(worlds(family))
    answers, labels = [], []
    for roles, bits, shared in population:
        action, background, observer = roles
        gain = bits[action]
        answers.append(sum(receipt(roles, bits, shared, *probe) << k
                           for k, probe in enumerate(INTERVENE)))
        labels.append((action, gain, gain ^ shared, background, observer, (action, gain ^ shared)))

    result = {}
    for target, values in zip(TARGETS, zip(*labels)):
        failures = []
        for mask in range(256):
            groups = {}
            for index, answer in enumerate(answers):
                groups.setdefault(answer & mask, []).append(index)
            # The first member of any mixed group has a disagreeing partner.
            witness = next(([group[0], j] for group in groups.values() for j in group[1:]
                            if values[group[0]] != values[j]), None)
            failures.append(witness)
        good = {mask for mask, pair in enumerate(failures) if pair is None}
        result[target] = {
            "aliases": failures,
            "minimal": sorted(m for m in good if not any(n != m and n & m == n for n in good)),
            "probes": min(map(int.bit_count, good), default=None),
            "toggles": min(((m >> 2).bit_count() for m in good), default=None),
        }
    return result


def evidence():
    return {**protocol(STUDY), "probes": list(map(list, INTERVENE)),
            "families": {family: census(family) for family in FAMILIES}}


def reference(shared_allowed):
    # Compute reply words algebraically. A toggle on the gain channel
    # complements only the command-one reply, other channels complement both.
    table = []
    for a, b, o in permutations(range(3)):
        for bits, extra in product(product(range(2), repeat=3), range(1 + shared_allowed)):
            slope = (bits[a] + extra) % 2
            offset = (bits[b] + bits[o]) % 2
            baseline = offset + 2 * ((offset + slope) % 2)
            word = baseline * 85 ^ (252 - (4 << (2 * a)))
            table.append((word, dict(action=a, background=b, observer=o, physical=bits[a],
                                     accessible=slope, action_and_accessible=2 * a + slope)))

    # For each differing pair every subset of their agreement bits fails.
    result = {}
    for key in table[0][1]:
        aliases = [None] * 256
        for i, j in combinations(range(len(table)), 2):
            left, right = table[i], table[j]
            if left[1][key] == right[1][key]:
                continue
            agreement = 255 ^ left[0] ^ right[0]
            mask = agreement
            while True:
                if aliases[mask] is None:
                    aliases[mask] = [i, j]
                if not mask:
                    break
                mask = (mask - 1) & agreement
        minimal = [m for m, alias in enumerate(aliases) if alias is None and
                   all(aliases[m - bit] is not None for bit in (1 << k for k in range(8)) if m & bit)]
        result[key] = dict(aliases=aliases, minimal=minimal,
                           probes=min((bin(m).count("1") for m in minimal), default=None),
                           toggles=min((bin(m & 252).count("1") for m in minimal), default=None))
    return result


def verify(report):
    expected = {**protocol(STUDY), "probes": [list(p) for p in product(range(-1, 3), range(2))],
                "families": {"component_intervention": reference(False), "shared_change": reference(True)}}
    check_replay(report, expected, STUDY)
    return 2 * 256

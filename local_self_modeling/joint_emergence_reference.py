"""Independent port replay and pointwise verification of joint graph ranks."""

from array import array
from base64 import b64decode
from binascii import Error
from collections import Counter
from itertools import combinations
from sys import byteorder

from . import framework_reference as ports
from .evidence import EvidenceError, check_replay
from .joint_emergence import legacy, protocol

SIZE = 4**3 * 2**12
PERFECT = 16
RULES = ("strict", "neutral", "random")
SELECTORS = (65536, 16384, 4096)
BITS = tuple(2**bit for bit in range(12))


def unpack(value, size, *, ranks=False, maximum=None):
    try:
        raw = b64decode(value, validate=True)
    except (Error, TypeError, ValueError) as error:
        raise EvidenceError("invalid encoded joint certificate") from error
    if len(raw) != size * (4 if ranks else 1):
        raise EvidenceError("invalid joint certificate length")
    if not ranks:
        return raw
    result = array("i")
    result.frombytes(raw)
    if byteorder != "little":
        result.byteswap()
    limit = size if maximum is None else maximum
    if any(value < -1 or value >= limit for value in result):
        raise EvidenceError("rank outside the finite graph")
    return result


def edits(site):
    for unit in SELECTORS:
        current = site // unit % 4
        for new in range(4):
            if new != current:
                yield site + (new - current) * unit
    for unit in BITS:
        yield site - unit if site // unit % 2 else site + unit


def score_table(profile):
    scores = bytearray()
    for wiring in range(SIZE // 16):
        cases = []
        for context in ports.CONTEXTS:
            signal, _ = ports.course(profile, wiring, context)
            actuator, goal = context[2:]
            cases.append((2**(2 * signal + goal), context[actuator], goal))
        for table in range(16):
            scores.append(sum((effect + table // address % 2) % 2 == goal
                              for address, effect, goal in cases))
    return scores


def check_deployment(profile, entry, site):
    wiring, table = divmod(site, 16)
    router = [table // 2**index % 2 for index in range(4)]
    check_replay(entry["structure"], site, "winning structure")
    check_replay(entry["action_table"], table, "frozen table")
    original, annotated = [], []
    for context in ports.CONTEXTS:
        bit, history = ports.course(profile, wiring, context)
        goal = context[3]
        effect = context[context[2]]
        route, inverted_route = router[2 * bit + goal], router[2 * (1 - bit) + goal]
        outcome, inverted_outcome = (effect + route) % 2, (effect + inverted_route) % 2
        check_replay([router[2 * bit], outcome, inverted_outcome],
                     [effect, goal, 1 - goal], "prediction, deployment and causal effect")
        original.append({"context": list(context), "frozen_signal": bit, "action": route,
                         "outcome": outcome, "overridden_action": inverted_route,
                         "overridden_outcome": inverted_outcome})
        annotated.append({"context": list(context), "acquisition": history, "signal_before_goal": bit,
                          "prediction_before_goal": effect, "goal": goal, "command": route,
                          "outcome": goal, "inverted_signal": 1 - bit,
                          "inverted_command": inverted_route, "inverted_outcome": 1 - goal})
    ports.check_deployment(profile, {"candidate": wiring, "topology": entry["topology"],
                                     "cases": original}, router)
    check_replay(entry, {"structure": site, "action_table": table, "topology": entry["topology"],
                         "cases": annotated}, "complete pre-goal and intervention trace")


def row_for(scores, site, rule):
    value = scores[site]
    if value == PERFECT:
        return []
    return [other for other in edits(site)
            if rule == "random" or scores[other] > value or scores[other] == value and rule == "neutral"]


def check_path(record, scores, rule, ranks, failed):
    if (ranks[0] < 0) != failed:
        check_replay(record, None, "inapplicable zero witness")
        return
    if type(record) is not list or not record or record[0] != 0:
        raise EvidenceError("missing zero-start witness")
    seen = set()
    for index, site in enumerate(record):
        if type(site) is not int or not 0 <= site < len(scores):
            raise EvidenceError("invalid structure in zero witness")
        if site in seen:
            if not failed or index != len(record) - 1:
                raise EvidenceError("unexpected witness cycle")
            return
        seen.add(site)
        row = row_for(scores, site, rule)
        if failed:
            options = [other for other in row if ranks[other] == -1]
        else:
            options = [other for other in row if 0 <= ranks[other] == ranks[site] - 1]
        if options:
            if index + 1 == len(record) or record[index + 1] != min(options):
                raise EvidenceError("invalid local witness transition")
        elif index != len(record) - 1 or (row if failed else scores[site] != PERFECT):
            raise EvidenceError("invalid witness termination")
    if not failed and len(record) != ranks[0] + 1:
        raise EvidenceError("invalid zero-start witness length")


def shortest_child(children, ranks):
    return min((ranks[child] + 1 for child in children if ranks[child] >= 0), default=-1)


def check_rule(data, scores, rule, old):
    short, worst, trap = tuple(unpack(data[key], SIZE, ranks=True)
                              for key in ("shortest", "worst", "to_trap"))
    encoded_dead = unpack(data["dead_mask"], SIZE)
    old_dead = set(old["dead"])
    new_dead, cycle = None, None
    new_dead_count = edge_count = dead_count = 0
    for site, score in enumerate(scores):
        children = row_for(scores, site, rule)
        edge_count += len(children)
        is_dead = score != PERFECT and not children
        if encoded_dead[site] != is_dead:
            raise EvidenceError(f"invalid {rule} failure endpoint at {site}")
        dead_count += is_dead
        if is_dead and site // 16 not in old_dead:
            if new_dead is None:
                new_dead = site
            new_dead_count += 1
        if cycle is None:
            opposite = [child for child in children if scores[child] != PERFECT
                        and (rule == "random" or (rule == "neutral" and scores[child] == score))]
            if opposite:
                cycle = [site, min(opposite), site]
        if score == PERFECT:
            expected_short = expected_worst = 0
        else:
            expected_short = shortest_child(children, short)
            expected_worst = -1
            if children and all(worst[child] >= 0 for child in children):
                expected_worst = 1 + max(worst[child] for child in children)
        expected_trap = 0 if expected_short == -1 else shortest_child(children, trap)
        if (short[site], worst[site], trap[site]) != (expected_short, expected_worst, expected_trap):
            raise EvidenceError(f"invalid {rule} rank recurrence at {site}")

    check_path(data["zero_success"], scores, rule, short, False)
    check_path(data["zero_failure"], scores, rule, worst, True)
    check_replay(data, {**{key: data[key] for key in ("shortest", "worst", "to_trap", "dead_mask",
                                                    "zero_success", "zero_failure")},
                        "edge_count": edge_count, "dead_count": dead_count, "two_cycle": cycle,
                        "first_dead": encoded_dead.index(1) if dead_count else None,
                        "counts": [SIZE - short.count(-1), SIZE - worst.count(-1), trap.count(-1)]},
                 rule)
    comparison = {}
    for key, ranks in zip(("shortest", "worst", "to_trap"), (short, worst, trap)):
        counts = Counter((before == -1, after == -1)
                         for wiring, before in enumerate(old[key])
                         for after in ranks[16 * wiring:16 * wiring + 16])
        only_old = (True, False) if key == "to_trap" else (False, True)
        old_success = old[key].count(-1)
        if key != "to_trap":
            old_success = len(old[key]) - old_success
        comparison[key] = {"autotuned": 16 * old_success, "autotuning_only": counts[only_old],
                           "joint_only": counts[only_old[::-1]]}
    if rule == "strict":
        comparison["new_dead"] = {"count": new_dead_count, "first": new_dead}
    return comparison


def check_interactions(scores):
    found = {"joint_only": None, "superadditive": None}
    if min(scores) == max(scores):
        return found
    groups = [tuple(i * unit for i in (1, 2, 3)) for unit in SELECTORS]
    groups.extend((unit,) for unit in BITS)
    pairs = [(a, b) for left, right in combinations(groups, 2) for a in left for b in right]
    for site, start in enumerate(scores):
        for a, b in pairs:
            left, right, combined = scores[site ^ a], scores[site ^ b], scores[site ^ (a | b)]
            if found["joint_only"] is None and max(left, right) <= start < combined:
                found["joint_only"] = [site, site ^ a, site ^ b, site ^ (a | b)]
            if found["superadditive"] is None and min(left, right) > start and combined + start > left + right:
                found["superadditive"] = [site, site ^ a, site ^ b, site ^ (a | b)]
            if found["joint_only"] is not None and found["superadditive"] is not None:
                return found
    return found


def verify(report):
    spec = protocol("joint-emergence")
    old = legacy(spec["plan"])
    alias = [{"context": [b, 0, 0, 0], "required": b,
              "samples": [[0, 0], [1, 1], [0, 1], [0, 0]]} for b in (0, 1)]
    check_replay(report, {**spec, "profiles": report["profiles"], "blocked_alias": alias}, "joint archive")
    check_replay(sorted(report["profiles"]), sorted(spec["plan"]["profiles"]), "complete profile census")
    for profile in spec["plan"]["profiles"]:
        data, source = report["profiles"][profile], old["profiles"][profile]
        scores = score_table(profile)
        if unpack(data["scores"], SIZE) != scores:
            raise EvidenceError(f"{profile} score census failed independent port replay")
        check_replay([max(scores[site:site + 16]) for site in range(0, SIZE, 16)],
                     source["scores"], f"{profile} all autotuned maxima")
        winners = [site for site, value in enumerate(scores) if value == PERFECT]
        check_replay(len(data["winners"]), len(winners), "complete perfect candidate census")
        for entry, site in zip(data["winners"], winners):
            check_deployment(profile, entry, site)
        comparison = {rule: check_rule(data["rules"][rule], scores, rule, source["rules"][rule])
                      for rule in RULES}
        check_replay(data, {"scores": data["scores"], "winners": data["winners"],
                            "rules": {rule: data["rules"][rule] for rule in RULES},
                            "autotuning": comparison, "interactions": check_interactions(scores),
                            "histogram": dict(Counter(map(str, scores)))}, profile)
    return SIZE * len(spec["plan"]["profiles"])

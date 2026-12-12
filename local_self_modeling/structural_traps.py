"""Improvement traps and false prefix checks following finite body rewrites."""

from collections import Counter
from itertools import permutations

from .evidence import EvidenceError, check_replay
from .formation_barriers import source_archive
from .framework import CONTEXTS
from .joint_emergence import protocol
from .local_emergence import ranks
from .structural_recovery import FLIPS, PROFILES, SITE_COUNT, independent, physical

STUDY = "structural-traps"
RULES = ("strict", "neutral")


def successor(scores, site, rule):
    if scores[site] == 16:
        return []
    return [site ^ mask for mask in FLIPS if scores[site ^ mask] >= scores[site] + (rule == "strict")]


def walk(start, ranks_, edges, failure):
    if (ranks_[start] == -1) != failure:
        return None
    path = [start]
    seen = {start}
    while edges[path[-1]]:
        here = path[-1]
        viable = [other for other in edges[here]
                  if ranks_[other] == (-1 if failure else ranks_[here] - 1)]
        if not viable:
            break
        other = min(viable)
        path.append(other)
        if other in seen:
            break
        seen.add(other)
    return path


def movements(scores):
    data = {}
    roots = [site for site, value in enumerate(scores) if value == 16]
    for rule in RULES:
        edges = [successor(scores, start, rule) for start in range(SITE_COUNT)]
        data[rule] = {"shortest": ranks(edges, roots), "worst": ranks(edges, roots, universal=True)}
    return data


def lookup():
    source, digest = source_archive()
    winner = source["profiles"]["standard"]["winners"][0]["structure"]
    return winner // SITE_COUNT * SITE_COUNT, digest


def comparisons(base, atlas, body):
    rows = []
    for before, after in permutations(PROFILES, 2):
        source = atlas[before]["scores"]
        target = atlas[after]["scores"]
        entries = []
        for site, original in enumerate(source):
            if original != 16:
                continue
            first_bad = next((i for i, context in enumerate(CONTEXTS, 1)
                              if not body(base, site, after, context)), None)
            rules = {}
            for rule in RULES:
                short = atlas[after]["moves"][rule]["shortest"]
                worst = atlas[after]["moves"][rule]["worst"]
                edges = [successor(target, here, rule) for here in range(SITE_COUNT)]
                reset = short[0] >= 0
                reuse = short[site] >= 0
                rules[rule] = {"reset": [short[0], worst[0]], "reuse": [short[site], worst[site]],
                               "existence_change": int(reuse) - int(reset),
                               "universal_change": int(worst[site] >= 0) - int(worst[0] >= 0),
                               "success": walk(site, short, edges, False),
                               "avoidance": walk(site, worst, edges, True)}
            entries.append({"old_structure": site, "new_score": target[site], "first_bad_action": first_bad,
                            "false_success_prefixes": [] if first_bad is None else list(range(1, first_bad)),
                            "rules": rules})
        rows.append({"before": before, "after": after, "entries": entries})
    return rows


def summarize(rows):
    effects = {rule: Counter() for rule in RULES}
    false_prefixes = Counter()
    for row in rows:
        for entry in row["entries"]:
            for rule, detail in entry["rules"].items():
                effects[rule][str(detail["existence_change"])] += 1
            false_prefixes.update(map(str, entry["false_success_prefixes"]))
    return {"existence_change": {rule: dict(counts) for rule, counts in effects.items()},
            "false_success_prefixes": dict(false_prefixes)}


def evidence():
    report = protocol(STUDY)
    base, report["joint_archive_sha256"] = lookup()
    report["selector_base"] = base
    atlas = {}
    for law in PROFILES:
        scores = [sum(physical(base, site, law, context) for context in CONTEXTS) for site in range(SITE_COUNT)]
        atlas[law] = {"scores": scores, "moves": movements(scores)}
    report["atlas"] = atlas
    report["comparisons"] = comparisons(base, atlas, physical)
    report["summary"] = summarize(report["comparisons"])
    return report


def check_movements(data, scores, rule):
    short, worst = data["shortest"], data["worst"]
    for column in (short, worst):
        if len(column) != SITE_COUNT or any(type(rank) is not int or not -1 <= rank < SITE_COUNT for rank in column):
            raise EvidenceError("invalid structural recovery rank")
    for site, value in enumerate(scores):
        alternatives = []
        if value != 16:
            for position in range(12):
                other = site ^ 2**position
                if value < scores[other] or value == scores[other] and rule == "neutral":
                    alternatives.append(other)
        earliest = min((short[here] + 1 for here in alternatives if short[here] >= 0), default=-1)
        latest = -1
        if alternatives and all(worst[here] >= 0 for here in alternatives):
            latest = 1 + max(worst[here] for here in alternatives)
        actual = [short[site], worst[site]]
        check_replay(actual, [0, 0] if value == 16 else [earliest, latest], "exact structural trap ranks")


def verify(report):
    spec = protocol(STUDY)
    base, digest = lookup()
    check_replay(report, {**spec, "selector_base": base, "joint_archive_sha256": digest,
                          "atlas": report["atlas"], "comparisons": report["comparisons"],
                          "summary": report["summary"]}, STUDY)
    check_replay(sorted(report["atlas"]), sorted(PROFILES), "all registered laws")
    for law, record in report["atlas"].items():
        scores = [sum(independent(base, site, law, context) for context in CONTEXTS) for site in range(SITE_COUNT)]
        check_replay(record["scores"], scores, "independent law scoring")
        check_replay(sorted(record["moves"]), sorted(RULES), "all registered acceptance rules")
        for rule, moves in record["moves"].items():
            check_movements(moves, scores, rule)
    rows = comparisons(base, report["atlas"], independent)
    check_replay(report["comparisons"], rows, "recovery and stale-prefix witnesses")
    check_replay(report["summary"], summarize(rows), "complete trade-off accounting")
    return len(PROFILES) * SITE_COUNT

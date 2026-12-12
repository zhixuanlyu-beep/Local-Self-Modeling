"""Local joint edits and exhaustive, offline analysis of their transition graph."""

from array import array
from base64 import b64encode
from collections import Counter, deque
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from sys import byteorder

from .evidence import EvidenceError
from .framework import BITS, CAPACITY, CONTEXTS, SLOTS, BodyEpisode, acquire, assemble
from .validation import read_json, read_validation

ROOT = Path(__file__).resolve().parents[1]
SIZE = 16 * CAPACITY
PERFECT = len(CONTEXTS)
RULES = ("strict", "neutral", "random")
EDIT_GROUPS = tuple(tuple(delta << shift for delta in (1, 2, 3)) for shift in (16, 14, 12))
EDIT_GROUPS += tuple((1 << shift,) for shift in range(12))
EDITS = tuple(mask for group in EDIT_GROUPS for mask in group)
EDIT_PAIRS = tuple((first, second) for left, right in combinations(EDIT_GROUPS, 2)
                   for first in left for second in right)


def protocol(study):
    raw = (ROOT / "experiments" / f"{study}.json").read_bytes()
    return {"study": study, "plan": read_json(raw), "preregistration_sha256": sha256(raw).hexdigest()}


def legacy(plan):
    path = ROOT / "results" / "local-emergence.json.gz"
    if sha256(path.read_bytes()).hexdigest() != plan["baseline_archive_sha256"]:
        raise EvidenceError("local-emergence comparison requires the pinned archive")
    return read_validation(path)


def pack(values):
    if isinstance(values, array) and byteorder != "little":
        values = array(values.typecode, values)
        values.byteswap()
    return b64encode(bytes(values)).decode("ascii")


def command(table, bit, goal):
    return table >> (2 * bit + goal) & 1


def evaluate(profile, structure, *, episode_factory=BodyEpisode):
    """Run the current table once per case. Only Boolean receipts leave evaluation."""
    wiring, table = divmod(structure, 16)
    wiring = assemble(wiring, SLOTS)
    result = 0
    for context in CONTEXTS:
        episode = episode_factory(profile, context)
        signal = acquire(wiring, episode, BITS)
        goal = episode.reveal(signal)
        result += episode.act(command(table, signal.bit, goal)).successful
    return result


def choose(score, current, rule, random):
    """One search step with a receipt scorer and a uniform choice interface."""
    if rule not in RULES:
        raise ValueError("unknown joint edit rule")
    value = score(current)
    if value == PERFECT:
        return None
    proposals = [current ^ edit for edit in EDITS]
    if rule != "random":
        minimum = value + (rule == "strict")
        proposals = [candidate for candidate in proposals if score(candidate) >= minimum]
    return random.choice(proposals) if proposals else None


def deploy(profile, structure):
    wiring, table = divmod(structure, 16)
    wiring = assemble(wiring, SLOTS)
    rows = []
    for context in CONTEXTS:
        episode = BodyEpisode(profile, context)
        history = []
        signal = acquire(wiring, episode, BITS, details=history)
        prediction = command(table, signal.bit, 0)
        goal = episode.reveal(signal)
        route = command(table, signal.bit, goal)
        outcome = episode.act(route).outcome
        intervened = BodyEpisode(profile, context)
        matched = acquire(wiring, intervened, BITS)
        override = command(table, 1 - matched.bit, intervened.reveal(matched))
        rows.append({"context": list(context), "acquisition": history, "signal_before_goal": signal.bit,
                     "prediction_before_goal": prediction, "goal": goal, "command": route, "outcome": outcome,
                     "inverted_signal": 1 - matched.bit, "inverted_command": override,
                     "inverted_outcome": intervened.act(override).outcome})
    return {"structure": structure, "action_table": table, "topology": wiring.topology(), "cases": rows}


def successors(scores, site, rule):
    score = scores[site]
    if score == PERFECT:
        return []
    if rule == "random":
        return [site ^ mask for mask in EDITS]
    threshold = score + (rule == "strict")
    return [site ^ mask for mask in EDITS if scores[site ^ mask] >= threshold]


def reverse_ranks(scores, rule, roots, pending=None):
    """Traverse the implicit reverse graph. Pending counts implement universal ranks."""
    distance = array("i", [-1]) * len(scores)
    queue = deque(roots)
    for site in queue:
        distance[site] = 0
    limit = 17 if rule == "random" else 0
    while queue:
        site = queue.popleft()
        ceiling = limit or (scores[site] + (rule == "neutral"))
        next_rank = distance[site] + 1
        for mask in EDITS:
            parent = site ^ mask
            value = scores[parent]
            if distance[parent] >= 0 or value == PERFECT or value >= ceiling:
                continue
            if pending is not None:
                pending[parent] -= 1
                if pending[parent]:
                    continue
            distance[parent] = next_rank
            queue.append(parent)
    return distance


def path_witness(scores, rule, ranks, *, failure=False, start=0):
    if (ranks[start] < 0) != failure:
        return None
    path = [start]
    visited = {start}
    while True:
        here = path[-1]
        row = successors(scores, here, rule)
        if failure:
            options = [site for site in row if ranks[site] < 0]
        else:
            options = [site for site in row if ranks[site] == ranks[here] - 1 and ranks[site] >= 0]
        if not options:
            return path
        following = min(options)
        path.append(following)
        if following in visited:
            return path
        visited.add(following)


def rule_certificate(scores, rule, winners):
    pending = bytearray(len(scores))
    dead = bytearray(len(scores))
    cycle = None
    for site, score in enumerate(scores):
        row = successors(scores, site, rule)
        pending[site] = len(row)
        dead[site] = score < PERFECT and not row
        if cycle is None and rule != "strict":
            back = [other for other in row if scores[other] != PERFECT
                    and (rule == "random" or scores[other] == score)]
            if back:
                cycle = [site, min(back), site]
    edge_count = sum(pending)
    shortest = reverse_ranks(scores, rule, winners)
    worst = reverse_ranks(scores, rule, winners, pending)
    trap = reverse_ranks(scores, rule, (site for site, rank in enumerate(shortest) if rank < 0))
    return {"shortest": pack(shortest), "worst": pack(worst), "to_trap": pack(trap),
            "dead_mask": pack(dead), "edge_count": edge_count, "dead_count": sum(dead), "two_cycle": cycle,
            "first_dead": dead.index(1) if any(dead) else None,
            "counts": [len(scores) - shortest.count(-1), len(scores) - worst.count(-1), trap.count(-1)],
            "zero_success": path_witness(scores, rule, shortest),
            "zero_failure": path_witness(scores, rule, worst, failure=True)}, (shortest, worst, trap)


def interactions(scores):
    witnesses = {"joint_only": None, "superadditive": None}
    if len(set(scores)) == 1:
        return witnesses
    for site, score in enumerate(scores):
        for first, second in EDIT_PAIRS:
            a, b = scores[site ^ first] - score, scores[site ^ second] - score
            combined = scores[site ^ first ^ second] - score
            if witnesses["joint_only"] is None and a <= 0 and b <= 0 < combined:
                witnesses["joint_only"] = [site, site ^ first, site ^ second, site ^ first ^ second]
            if witnesses["superadditive"] is None and a > 0 and b > 0 and combined > a + b:
                witnesses["superadditive"] = [site, site ^ first, site ^ second, site ^ first ^ second]
            if all(witnesses.values()):
                return witnesses
    return witnesses


def control(scores, ranks, rule, old):
    comparison = {}
    for column, key in enumerate(("shortest", "worst", "to_trap")):
        old_ranks = old["rules"][rule][key]
        old_success = [(rank < 0 if column == 2 else rank >= 0) for rank in old_ranks]
        joint_success = [(rank < 0 if column == 2 else rank >= 0) for rank in ranks[column]]
        gains = sum(old_success[site // 16] and not after for site, after in enumerate(joint_success))
        losses = sum(after and not old_success[site // 16] for site, after in enumerate(joint_success))
        comparison[key] = {"autotuned": sum(old_success) * 16, "autotuning_only": gains,
                           "joint_only": losses}
    if rule == "strict":
        old_dead = set(old["rules"][rule]["dead"])
        new_dead = [site for site, score in enumerate(scores) if site // 16 not in old_dead
                    and score < PERFECT and not successors(scores, site, rule)]
        comparison["new_dead"] = {"count": len(new_dead), "first": next(iter(new_dead), None)}
    return comparison


def census(profile, old):
    scores = bytes(evaluate(profile, site) for site in range(SIZE))
    maxima = [max(scores[site:site + 16]) for site in range(0, SIZE, 16)]
    if maxima != old["scores"]:
        raise EvidenceError(f"{profile} joint maxima disagree with the pinned control")
    winners = [site for site, score in enumerate(scores) if score == PERFECT]
    rules, comparison = {}, {}
    for rule in RULES:
        rules[rule], ranks = rule_certificate(scores, rule, winners)
        comparison[rule] = control(scores, ranks, rule, old)
    return {"scores": pack(scores), "histogram": dict(sorted(Counter(map(str, scores)).items())),
            "winners": [deploy(profile, site) for site in winners], "rules": rules,
            "autotuning": comparison, "interactions": interactions(scores)}


def evidence():
    report = protocol("joint-emergence")
    old = legacy(report["plan"])
    report["profiles"] = {profile: census(profile, old["profiles"][profile])
                          for profile in report["plan"]["profiles"]}
    report["blocked_alias"] = old["alias"]
    return report

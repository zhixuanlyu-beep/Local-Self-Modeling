"""Exact minimax costs in the outcome-scored joint structure graph."""

from array import array
from collections import Counter, deque
from hashlib import sha256

from .evidence import EvidenceError
from .joint_emergence import EDITS, PERFECT, ROOT, SIZE, pack, protocol
from .joint_emergence_reference import unpack
from .validation import read_validation

INFINITY = 255


def source_archive():
    path = ROOT / "results" / "joint-emergence.json.gz"
    return read_validation(path), sha256(path.read_bytes()).hexdigest()


def step_threshold(scores, winners, budget):
    """All winning starts at a single-step budget, with a terminating path forest."""
    following = array("i", [-1]) * len(scores)
    queue = deque(winners)
    for site in winners:
        following[site] = site
    while queue:
        site = queue.popleft()
        ceiling = scores[site] + budget
        for edit in EDITS:
            parent = site ^ edit
            if following[parent] < 0 and scores[parent] <= ceiling:
                following[parent] = site
                queue.append(parent)
    return following


def peak_threshold(scores, winners, budget):
    """Compute the greatest admissible initial historical peak for each structure."""
    following = array("i", [-1]) * len(scores)
    buckets = [deque() for _ in range(PERFECT + 1)]
    queued_at = [-1] * len(scores)
    for site in winners:
        buckets[PERFECT].append((site, site))
        queued_at[site] = PERFECT
    for peak in range(PERFECT, -1, -1):
        while buckets[peak]:
            site, child = buckets[peak].popleft()
            if following[site] >= 0:
                continue
            following[site] = child
            for edit in EDITS:
                parent = site ^ edit
                value = scores[parent]
                if following[parent] < 0 and value <= peak:
                    limit = min(peak, value + budget)
                    if limit > queued_at[parent]:
                        queued_at[parent] = limit
                        buckets[limit].append((parent, site))
    return following


def path_to_success(following, start):
    path = [start]
    while following[path[-1]] != path[-1]:
        path.append(following[path[-1]])
    return path


def costs(scores, winners, threshold, nondecreasing):
    minimum = bytearray([INFINITY]) * len(scores)
    if not winners:
        return minimum, []
    witnesses = []
    for budget in range(PERFECT + 1):
        following = nondecreasing if budget == 0 else threshold(scores, winners, budget)
        first = None
        for site, child in enumerate(following):
            if child >= 0 and minimum[site] == INFINITY:
                minimum[site] = budget
                if first is None:
                    first = site
        if first is not None:
            witnesses.append({"budget": budget, "path": path_to_success(following, first)})
        if INFINITY not in minimum:
            break
    return minimum, witnesses


def failure_cycles(scores):
    """Find a lasso that visits two distinct nonterminal scores, or a flat cycle."""
    flat = None
    first_by_drop = {}
    constant = min(scores) == max(scores)
    for site, value in enumerate(scores):
        if value == PERFECT:
            continue
        for other in sorted(site ^ mask for mask in EDITS):
            difference = scores[other] - value
            if other <= site or scores[other] == PERFECT:
                continue
            if difference == 0 and flat is None:
                flat = [site, other, site]
            elif difference:
                first_by_drop.setdefault(abs(difference), [site, other, site])
        if flat and (1 in first_by_drop or constant):
            break
    report = {}
    for budget in range(1, PERFECT + 1):
        candidates = [path for drop, path in first_by_drop.items() if drop <= budget]
        report[str(budget)] = min(candidates, default=flat)
    return report


def census(data):
    scores = unpack(data["scores"], SIZE)
    winners = [site for site, score in enumerate(scores) if score == PERFECT]
    nondecreasing = step_threshold(scores, winners, 0)
    neutral = unpack(data["rules"]["neutral"]["shortest"], SIZE, ranks=True)
    if any((x == -1) != (y == -1) for x, y in zip(nondecreasing, neutral)):
        raise EvidenceError("zero step cost disagrees with neutral reachability")
    result = {}
    for name, threshold in (("single_step", step_threshold), ("drawdown", peak_threshold)):
        minimum, witnesses = costs(scores, winners, threshold, nondecreasing)
        result[name] = {"minimum": pack(minimum), "counts": dict(Counter(map(str, minimum))),
                        "witnesses": witnesses}
    result["failure_cycles"] = failure_cycles(scores)
    return result


def evidence():
    report = protocol("formation-barriers")
    source, report["joint_archive_sha256"] = source_archive()
    report["profiles"] = {name: census(data) for name, data in source["profiles"].items()}
    return report

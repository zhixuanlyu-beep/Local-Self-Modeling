"""Independent reachability and path checking for formation-loss certificates."""

from collections import Counter
from hashlib import sha256

from .evidence import EvidenceError, check_replay
from .joint_emergence import ROOT, protocol
from .joint_emergence_reference import PERFECT, SIZE, edits, score_table, unpack
from .validation import read_validation

INFINITY = 255


def reachable(scores, budget, drawdown):
    """Reverse worklist. For each site keep the largest compatible historical peak."""
    ceiling = [-1] * SIZE
    stack = []
    for site, value in enumerate(scores):
        if value == PERFECT:
            ceiling[site] = PERFECT
            stack.append(site)
    while stack:
        child = stack.pop()
        for site in edits(child):
            if drawdown:
                limit = min(ceiling[child], scores[site] + budget)
                feasible = scores[site] <= limit
            else:
                limit = PERFECT
                feasible = scores[site] <= scores[child] + budget
            if feasible and limit > ceiling[site]:
                ceiling[site] = limit
                stack.append(site)
    return ceiling


def exact_costs(scores, neutral, drawdown):
    costs = bytearray(0 if site >= 0 else INFINITY for site in neutral)
    if not any(score == PERFECT for score in scores):
        return costs
    for budget in range(1, PERFECT + 1):
        if INFINITY not in costs:
            break
        for site, cap in enumerate(reachable(scores, budget, drawdown)):
            if cap >= 0 and costs[site] == INFINITY:
                costs[site] = budget
    return costs


def verify_witnesses(witnesses, scores, values, counts, measure):
    budgets = sorted(int(budget) for budget in counts if int(budget) != INFINITY)
    check_replay([row["budget"] for row in witnesses], budgets, "all finite barrier witnesses")
    for witness in witnesses:
        budget, path = witness["budget"], witness["path"]
        if type(path) is not list or not path or any(type(site) is not int or not 0 <= site < SIZE for site in path):
            raise EvidenceError("invalid barrier path")
        check_replay(path[0], values.index(budget), "first start at the stated barrier")
        check_replay(scores[path[-1]], PERFECT, "barrier path reaches a frozen structure")
        peak = scores[path[0]]
        losses = [0]
        for site, child in zip(path, path[1:]):
            if scores[site] == PERFECT or child not in edits(site):
                raise EvidenceError("nonlocal or post-freeze barrier path")
            losses.append((peak if measure == "drawdown" else scores[site]) - scores[child])
            peak = max(peak, scores[child])
        check_replay(max(losses), budget, "realized barrier")


def verify_cycles(cycles, scores):
    check_replay(sorted(cycles), sorted(str(budget) for budget in range(1, PERFECT + 1)), "cycle budgets")
    for budget, path in cycles.items():
        if path is None:
            # A two-cycle exists exactly when some nonterminal edge is reversible.
            if any(other > site and scores[other] != PERFECT and abs(value - scores[other]) <= int(budget)
                   for site, value in enumerate(scores) if value != PERFECT for other in edits(site)):
                raise EvidenceError("omitted reversible failure cycle")
            continue
        if (type(path) is not list or len(path) != 3 or any(type(site) is not int or not 0 <= site < SIZE
                                                           for site in path)):
            raise EvidenceError("invalid barrier cycle")
        site, other, final = path
        if (site != final or site == other or other not in edits(site) or scores[site] == PERFECT
                or scores[other] == PERFECT or abs(scores[site] - scores[other]) > int(budget)):
            raise EvidenceError("invalid reversible failure cycle")


def verify(report):
    spec = protocol("formation-barriers")
    path = ROOT / "results" / "joint-emergence.json.gz"
    source = read_validation(path)
    digest = sha256(path.read_bytes()).hexdigest()
    check_replay(report, {**spec, "profiles": report["profiles"], "joint_archive_sha256": digest},
                 "barrier archive")
    check_replay(sorted(report["profiles"]), ["blocked", "repaired", "standard"], "barrier profiles")
    for profile, data in report["profiles"].items():
        scores = score_table(profile)
        joint = source["profiles"][profile]
        check_replay(unpack(joint["scores"], SIZE) == scores, True, "source scores")
        original_neutral = unpack(joint["rules"]["neutral"]["shortest"], SIZE, ranks=True)
        neutral = reachable(scores, 0, False)
        check_replay(all((a >= 0) == (b >= 0) for a, b in zip(original_neutral, neutral)),
                     True, "source neutral reachability")
        for measure in ("single_step", "drawdown"):
            row = data[measure]
            values = exact_costs(scores, neutral, measure == "drawdown")
            check_replay(unpack(row["minimum"], SIZE) == values, True, f"{profile} {measure} minimum")
            counts = dict(Counter(map(str, values)))
            check_replay(row["counts"], counts, "all minimum levels")
            verify_witnesses(row["witnesses"], scores, values, counts, measure)
        verify_cycles(data["failure_cycles"], scores)
    return SIZE * len(report["profiles"])

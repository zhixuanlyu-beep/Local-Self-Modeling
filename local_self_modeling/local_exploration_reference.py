"""Independent checks for reduced exploration graphs and deterministic traversal."""

from .evidence import EvidenceError, check_replay
from .formation_barriers import source_archive
from .joint_emergence import protocol
from .joint_emergence_reference import PERFECT, SIZE, score_table, unpack


def histories(state, policy, scores):
    position, *record = state
    if scores[position] == 16:
        return []
    choices = [position + (2**bit if position // 2**bit % 2 == 0 else -(2**bit)) for bit in range(5)]
    if policy == "memoryless":
        return [(child,) for child in choices]
    if policy == "best_restore":
        best, = record
        records = [(child, max((best, child), key=scores.__getitem__)) for child in choices]
        return records + ([(best, best)] if best != position else [])
    history = [position, *record][:1 if policy == "no_backtrack" else 3]
    return [(child, *history) for child in choices if child not in record]


def check_graph(scores, policy, data):
    states = list(map(tuple, data["states"]))
    roots = [(site, site) if policy == "best_restore" else (site,) for site in range(32)]
    check_replay(states[:32] == roots, True, "all initial histories")
    index = {state: i for i, state in enumerate(states)}
    check_replay(len(index), len(states), "unique augmented state")
    ordered = roots.copy()
    observed = set(roots)
    edges = []
    for state in ordered:
        successors = histories(state, policy, scores)
        for successor in successors:
            if successor not in observed:
                observed.add(successor)
                ordered.append(successor)
        edges.append([index[child] for child in successors])
    check_replay(states == ordered, True, "complete reachable augmented graph")
    shortest, worst, trap = data["ranks"]
    for ranks in (shortest, worst, trap):
        if len(ranks) != len(states) or any(type(rank) is not int or not -1 <= rank < len(states) for rank in ranks):
            raise EvidenceError("invalid exploration ranks")
    for site, children in enumerate(edges):
        success = scores[states[site][0]] == PERFECT
        minimum = min((shortest[child] + 1 for child in children if shortest[child] >= 0), default=-1)
        maximum = -1
        if children and all(worst[child] >= 0 for child in children):
            maximum = max(worst[child] for child in children) + 1
        distance_to_trap = min((trap[child] + 1 for child in children if trap[child] >= 0), default=-1)
        check_replay([shortest[site], worst[site], trap[site]],
                     [0 if success else minimum, 0 if success else maximum,
                      0 if shortest[site] == -1 else distance_to_trap], "augmented recurrence")
    path = data["zero_failure"]
    if worst[0] >= 0:
        check_replay(path, None, "inapplicable failure witness")
    else:
        current = 0
        expected = [0]
        visited = {0}
        while edges[current]:
            current = min(child for child in edges[current] if worst[child] == -1)
            expected.append(current)
            if current in visited:
                break
            visited.add(current)
        check_replay(path, expected, "augmented failure witness")


def dfs_replay(start, scores, masks=None, observed_scores=None):
    """Rebuild a pre-order traversal via a local cursor per open node."""
    if masks is None:
        masks = tuple(2**position for position in range(5))
    if observed_scores is not None:
        observed_scores.append(scores[start])
    visited = {start}
    stack = [start]
    cursor = {start: 0}
    trace = [start]
    tested = 0
    max_depth = 1
    while stack and scores[stack[-1]] < 16:
        site = stack[-1]
        next_bit = cursor[site]
        if next_bit == len(masks):
            stack.pop()
            if stack:
                trace.append(stack[-1])
            continue
        cursor[site] += 1
        tested += 1
        child = site ^ masks[next_bit]
        if child not in visited:
            visited.add(child)
            stack.append(child)
            cursor[child] = 0
            trace.append(child)
            if observed_scores is not None:
                observed_scores.append(scores[child])
            max_depth = max(max_depth, len(stack))
    return {"formed": bool(stack), "score_blocks": len(visited), "physical_actions": 16 * len(visited),
            "proposals": tested, "peak_stack": max_depth, "trace": trace}


def verify(report):
    source, digest = source_archive()
    spec = protocol("local-exploration")
    spec["progress_proof"] = protocol("local-exploration-progress")
    check_replay(report, {**spec, "joint_archive_sha256": digest, "profiles": report["profiles"],
                          "online_full_trace": report["online_full_trace"]},
                 "exploration archive")
    check_replay(sorted(report["profiles"]), ["blocked", "repaired", "standard"], "exploration profiles")
    for profile, data in report["profiles"].items():
        scores = score_table(profile)
        if profile == "standard":
            verify_online(report["online_full_trace"], scores)
        winners = [site for site, score in enumerate(scores) if score == 16]
        check_replay([row["structure"] for row in source["profiles"][profile]["winners"]], winners,
                     "source winning structures")
        anchor = (min(winners) if winners else 0) // 32 * 32
        check_replay(data["anchor"], anchor, "reduced subcube")
        reduced = list(scores[anchor:anchor + 32])
        check_replay(data["scores"], reduced, "reduced physical scores")
        for policy in ("memoryless", "no_backtrack", "recent_three", "best_restore"):
            check_graph(reduced, policy, data["graphs"][policy])
        check_replay(data["dfs"], [dfs_replay(start, reduced) for start in range(32)], "online DFS accounting")
        count = SIZE if winners else 0
        check_replay(data["full"], {"winners": len(winners), "memoryless_probability_one": count,
                                   "no_backtrack_probability_one": count, "dfs_universal": count,
                                   "dfs_proposal_bound": 21 * SIZE, "dfs_backtrack_bound": SIZE - 1,
                                   "dfs_action_bound": 16 * SIZE,
                                   "history_capacity": {"memoryless": 0, "no_backtrack": 1, "recent_three": 3,
                                                        "best_restore": 1, "visited_dfs": SIZE},
                                   "recent_three_probability_one": count,
                                   "best_restore_probability_one": count}, "full graph bounds")
    return 3 * 32


def verify_online(data, scores):
    spec = protocol("local-exploration-full-trace")
    check_replay(data, {**spec, "trial": data["trial"]}, "online full-domain protocol")
    record = data["trial"]
    receipt = bytearray()
    masks = tuple(delta * 2**shift for shift in (16, 14, 12) for delta in (1, 2, 3))
    masks += tuple(2**position for position in range(12))
    expected = dfs_replay(0, scores, masks, receipt)
    linked = unpack(record["trace"], len(expected["trace"]), ranks=True, maximum=SIZE)
    # Movement traces may contain structure identifiers greater than the trace length.
    check_replay(list(linked), expected["trace"], "online local path")
    check_replay(unpack(record["receipts"], len(receipt)) == receipt, True, "online physical receipts")
    check_replay(record, {**expected, "trace": record["trace"], "receipts": record["receipts"]},
                 "full online traversal accounting")

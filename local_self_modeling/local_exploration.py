"""Explore with bounded local history, and compare exact progress certificates."""

from array import array

from .formation_barriers import source_archive
from .joint_emergence import EDITS, PERFECT, SIZE, evaluate, pack, protocol
from .joint_emergence_reference import unpack
from .local_emergence import ranks

POLICIES = ("memoryless", "no_backtrack", "recent_three", "best_restore")
WIDTH = 5
MASKS = tuple(1 << bit for bit in range(WIDTH))


def transition(state, memory, score):
    site, *history = state
    if score(site) == PERFECT:
        return
    for mask in MASKS:
        other = site ^ mask
        if memory == "best_restore":
            best = other if score(other) > score(history[0]) else history[0]
            yield other, best
        elif other not in history:
            keep = {"memoryless": 0, "no_backtrack": 1, "recent_three": 3}[memory]
            yield (other, *(site, *history)[:keep])
    if memory == "best_restore" and site != history[0]:
        yield history[0], history[0]


def visit(start, score, masks):
    """Run local DFS online. Previously visited scores and proposal cursors are retained."""
    visited = {start}
    stack = [(start, score(start), iter(masks))]
    trace = [start]
    actions = 16
    proposals = 0
    depth = 1
    while stack:
        site, value, choices = stack[-1]
        if value == PERFECT:
            break
        mask = next(choices, None)
        if mask is None:
            stack.pop()
            if stack:
                trace.append(stack[-1][0])
            continue
        proposals += 1
        other = site ^ mask
        if other in visited:
            continue
        visited.add(other)
        trace.append(other)
        stack.append((other, score(other), iter(masks)))
        actions += 16
        depth = max(depth, len(stack))
    return {"formed": bool(stack), "score_blocks": len(visited), "physical_actions": actions,
            "proposals": proposals, "peak_stack": depth, "trace": trace}


def collect(scores, memory):
    initial = [(site, site) if memory == "best_restore" else (site,) for site in range(len(scores))]
    states = list(initial)
    index = {state: i for i, state in enumerate(states)}
    children = []
    for state in states:
        row = []
        for successor in transition(state, memory, scores.__getitem__):
            if successor not in index:
                index[successor] = len(states)
                states.append(successor)
            row.append(index[successor])
        children.append(row)
    return states, children


def graph_evidence(scores, memory):
    states, edges = collect(scores, memory)
    goals = [i for i, state in enumerate(states) if scores[state[0]] == PERFECT]
    possible = ranks(edges, goals)
    worst = ranks(edges, goals, universal=True)
    trap = ranks(edges, (site for site, value in enumerate(possible) if value < 0))
    zero = []
    site = 0
    while site not in zero and site not in goals:
        zero.append(site)
        remaining = [child for child in edges[site] if worst[child] < 0]
        if not remaining:
            return {"states": [list(state) for state in states], "ranks": [possible, worst, trap],
                    "zero_failure": zero if worst[0] < 0 else None}
        site = min(remaining)
    zero.append(site)
    return {"states": [list(state) for state in states], "ranks": [possible, worst, trap],
            "zero_failure": zero if worst[0] < 0 else None}


def full_guarantees(winners):
    # This count bound includes each cursor slot in the graph at exhaustion.
    return {"winners": len(winners), "memoryless_probability_one": SIZE if winners else 0,
            "no_backtrack_probability_one": SIZE if winners else 0,
            "dfs_universal": SIZE if winners else 0,
            "dfs_proposal_bound": SIZE * len(EDITS), "dfs_backtrack_bound": SIZE - 1,
            "dfs_action_bound": 16 * SIZE,
            "history_capacity": {"memoryless": 0, "no_backtrack": 1, "recent_three": 3,
                                 "best_restore": 1, "visited_dfs": SIZE},
            "recent_three_probability_one": SIZE if winners else 0,
            "best_restore_probability_one": SIZE if winners else 0}


def evidence():
    report = protocol("local-exploration")
    report["progress_proof"] = protocol("local-exploration-progress")
    source, report["joint_archive_sha256"] = source_archive()
    report["profiles"] = {}
    for profile, data in source["profiles"].items():
        scores = unpack(data["scores"], SIZE)
        winners = [winner["structure"] for winner in data["winners"]]
        anchor = (min(winners) if winners else 0) // (2**WIDTH) * (2**WIDTH)
        reduced = scores[anchor:anchor + 2**WIDTH]
        report["profiles"][profile] = {"anchor": anchor, "scores": list(reduced),
            "graphs": {memory: graph_evidence(reduced, memory) for memory in POLICIES},
            "dfs": [visit(start, reduced.__getitem__, MASKS) for start in range(len(reduced))],
            "full": full_guarantees(winners)}
    receipts = bytearray()

    def measure(site):
        score = evaluate("standard", site)
        receipts.append(score)
        return score

    trial = visit(0, measure, EDITS)
    trial["trace"] = pack(array("i", trial["trace"]))
    trial["receipts"] = pack(receipts)
    report["online_full_trace"] = {**protocol("local-exploration-full-trace"), "trial": trial}
    return report

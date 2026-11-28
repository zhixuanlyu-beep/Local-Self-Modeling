"""Exhaustively audit black-box self-model discovery and its evidence limits."""

from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .task_discovery import ReceiptModel, discover_model
from .task_transfer import shortest_receipt_difference
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "task-discovery.json"
UNARY = ("tick",)
BINARY = ("a", "b")


def disagreement(left, right, left_start=0, right_start=0):
    """Return a shortest distinguishing word, or certify product equivalence."""
    check_replay(left.commands, right.commands, "identical command menus")
    return shortest_receipt_difference(left.commands, left.transitions, left_start, right.transitions, right_start)


def verify_model(physical, model, bound):
    check_replay(1 <= len(model.transitions) <= bound, True, "declared state bound")
    check_replay(disagreement(physical, model), None, "same receipt function on every finite word")
    reached, pending = set(), [0]
    while pending:
        state = pending.pop()
        if state not in reached:
            reached.add(state)
            pending.extend(after for _, after in model.transitions[state])
    check_replay(reached, set(range(len(model.transitions))), "all model states are reachable")
    for left, right in combinations(sorted(reached), 2):
        check_replay(disagreement(model, model, left, right) is not None, True, "every model state is necessary")


def learn(physical, bound):
    episodes = 0

    def reset_query(word):
        nonlocal episodes
        check_replay(len(word), 2 * bound - 1, "preregistered maximum command depth")
        episodes += 1
        return physical.predict(word)

    model = discover_model(physical.commands, bound, reset_query)
    check_replay(episodes, len(physical.commands) ** (2 * bound - 1), "complete reset-query coverage")
    verify_model(physical, model, bound)
    return model, episodes


def period_pair(bound):
    if bound == 1:
        return ReceiptModel(UNARY, (((0, 0),),)), ReceiptModel(UNARY, (((1, 0),),))
    left = tuple(((int(state == bound - 1), (state + 1) % bound),) for state in range(bound))
    right = left[:-1] + (((1, 1),),)
    return ReceiptModel(UNARY, left), ReceiptModel(UNARY, right)


def depth_controls(bounds):
    controls = []
    for bound in bounds:
        depth = 2 * bound - 1
        left, right = period_pair(bound)
        witness = disagreement(left, right)
        check_replay(witness, UNARY * depth, "sharp universal depth lower bound")
        for plant in (left, right):
            learn(plant, bound)

        zero = ReceiptModel(UNARY, (((0, 0),),))
        slow = ReceiptModel(UNARY, tuple(((0, i + 1),) for i in range(depth)) + (((1, depth),),))
        late = disagreement(zero, slow)
        check_replay(late, UNARY * (depth + 1), "arbitrarily late evidence without a state bound")
        controls.append({"state_bound": bound, "first_disagreement": depth,
                         "receipts": [plant.predict(witness) for plant in (left, right)],
                         "larger_body_first_disagreement": len(late)})
    return controls


def hidden_word(secret):
    length = len(secret)
    rows = []
    for i, expected in enumerate(secret):
        rows.append(tuple((int(i == length - 1 and command == expected), i + 1 if command == expected else length)
                          for command in BINARY))
    rows.append(((0, length),) * len(BINARY))
    return ReceiptModel(BINARY, tuple(rows))


def episode_controls(bounds):
    zero = ReceiptModel(BINARY, (((0, 0), (0, 0)),))
    controls = []
    for bound in bounds:
        words = tuple(product(BINARY, repeat=bound - 1))
        for secret in words:
            physical = hidden_word(secret)
            check_replay(disagreement(zero, physical), secret, "hidden prefix is a shortest witness")
            observed = [word for word in words if any(physical.predict(word))]
            check_replay(observed, [secret], "one candidate prefix excluded per zero episode")
            check_replay(physical.transitions[-1], ((0, bound - 1),) * len(BINARY), "failure is absorbing")
        controls.append({"state_bound": bound, "incompatible_hidden_prefixes": len(words)})

    no_reset = []
    for first in BINARY:
        missed = next(command for command in BINARY if command != first)
        physical = hidden_word((missed,))
        seen, after = physical.transitions[0][BINARY.index(first)]
        check_replay(seen, 0, "first choice sees no disagreement")
        check_replay(disagreement(zero, physical, 0, after), None, "every continuation without reset agrees")
        check_replay(disagreement(zero, physical), (missed,), "reset exposes the missed first-step distinction")
        no_reset.append({"first": first, "missed": missed})
    return {"episodes": controls, "without_reset": no_reset}


def census(sizes, total):
    grid, counts = EvidenceDigest(), {}
    for size in sizes:
        minimal_counts, behavior_classes = Counter(), set()
        alphabet = tuple(product(range(2), range(size)))
        for cells in product(alphabet, repeat=len(BINARY) * size):
            transitions = tuple(cells[i:i + len(BINARY)] for i in range(0, len(cells), len(BINARY)))
            plant = ReceiptModel(BINARY, transitions)
            model, episodes = learn(plant, size)
            minimal_counts[len(model.transitions)] += 1
            behavior_classes.add(model.transitions)
            grid.record([size, transitions, model.transitions, episodes])
        counts[size] = {"cases": sum(minimal_counts.values()), "minimal_state_counts": dict(minimal_counts),
                        "distinct_receipt_models": len(behavior_classes), "queries_per_body": episodes}
    check_replay(grid.count, total, "all preregistered labeled tables")
    return {**grid.summary(), "by_physical_size": counts}


def evidence(transfer_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(transfer_path, plan["task_transfer_sha256"])
    check_replay(source["study"], "task-transfer", "pinned known-model transfer baseline")
    return {"study": "task-discovery", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "task_transfer_sha256": plan["task_transfer_sha256"],
            "depth_controls": depth_controls(plan["sharp_depth_bounds"]),
            "reset_controls": episode_controls(plan["hidden_word_bounds"]),
            "census": census(plan["census_sizes"], plan["census_cases"])}


def verify_task_discovery(stored, transfer_path):
    expected = read_json(canonical_json(evidence(transfer_path)))
    check_replay(stored, expected, "black-box self-model evidence")
    return expected["census"]["cases"]

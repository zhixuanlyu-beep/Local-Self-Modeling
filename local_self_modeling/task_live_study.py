"""Audit no-reset learning on every physical trajectory in the declared census."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .task_discovery import ReceiptModel, labeled_tables
from .task_discovery_study import BINARY, UNARY, disagreement, hidden_word, period_pair, verify_model
from .task_live import LiveLearner, bounded_family, compile_family, preset_word
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "task-live.json"


def physical_run(physical, run, bound):
    """Drive the real table with a single persistent state and no reset callback."""
    state = 0
    steps = []

    def interact(command):
        nonlocal state
        signal, state = physical.transitions[state][physical.commands.index(command)]
        steps.append((command, signal))
        return signal

    model, trace, rounds = run(interact)
    check_replay([(action, receipt) for action, receipt, _ in trace], steps, "one receipt per physical command")
    verify_model(physical, model, bound, physical_start=state)
    return {"model": model.transitions, "trace": trace, "rounds": rounds, "endpoint": state}


def controls():
    phases = tuple(ReceiptModel(UNARY, (((phase, 1),), ((1 - phase, 0),))) for phase in (0, 1))
    family = compile_family(UNARY, (body.transitions for body in phases))
    result = [physical_run(body, LiveLearner(family).adapt, 2) for body in phases]
    check_replay([row["trace"] for row in result], [[("tick", 0, 1)], [("tick", 1, 1)]],
                 "the receipts distinguish states that do not converge")
    check_replay(disagreement(*phases, 1, 1), ("tick",), "future behaviors stay different after the action")

    left = ReceiptModel(BINARY, (((0, 0), (0, 0)), ((0, 0), (1, 1))))
    right = ReceiptModel(BINARY, (((0, 1), (1, 0)), ((0, 1), (0, 1))))
    learner = LiveLearner(compile_family(BINARY, (left.transitions, right.transitions)))
    closed = [physical_run(body, lambda interact: learner.follow_preset(("a",), interact), 2) for body in (left, right)]
    check_replay(disagreement(left, right), ("b",), "the starting states have different counterfactuals")
    check_replay([row["trace"] for row in closed], [[("a", 0, 1)]] * 2, "merging has no distinguishing receipt")
    check_replay(closed[0]["model"], closed[1]["model"], "the shared current state has one receipt model")

    zero = ReceiptModel(BINARY, (((0, 0), (0, 0)),))
    missed_initial = []
    for picked, missed in (("a", "b"), ("b", "a")):
        hidden = hidden_word((missed,))
        observed, after = hidden.transitions[0][BINARY.index(picked)]
        check_replay(observed, 0, "first live action could miss the distinguishing receipt")
        check_replay(disagreement(zero, hidden), (missed,), "initial prediction would need the missed action")
        check_replay(disagreement(zero, hidden, 0, after), None, "all later receipts agree")
        missed_initial.append({"first": picked, "lost_initial_query": missed})

    delayed = []
    for bound in range(1, 9):
        pair = period_pair(bound)
        family = compile_family(UNARY, (body.transitions for body in pair))
        learner = LiveLearner(family)
        length = 2 * bound - 1
        for body in pair:
            run = physical_run(body, learner.adapt, bound)
            check_replay(len(run["trace"]), length, "no earlier current-state agreement on delayed pair")
        delayed.append({"state_bound": bound, "commands_before_consensus": length})
    return {"receipts_without_merging": result, "merging_without_new_information": closed,
            "initial_target_obstruction": missed_initial, "delayed_current_distinction": delayed}


def census(plan):
    grid, summary = EvidenceDigest(), {}
    for size in plan["census_sizes"]:
        family = bounded_family(BINARY, range(2), size)
        learner = LiveLearner(family)
        word, potential = (preset_word(family) if size in plan["preset_census_sizes"] else (None, None))
        lengths = Counter()
        max_rounds = 0
        for transitions in labeled_tables(len(BINARY), range(2), size):
            body = ReceiptModel(BINARY, transitions)
            adaptive = physical_run(body, learner.adapt, size)
            lengths[len(adaptive["trace"])] += 1
            for witness, before, after in adaptive["rounds"]:
                check_replay(len(witness) <= 2 * size - 1 and after < before, True, "every live witness achieves progress")
            max_rounds = max(max_rounds, len(adaptive["rounds"]))
            preset = None if word is None else physical_run(body, lambda interact: learner.follow_preset(word, interact), size)
            grid.record([size, transitions, adaptive, preset])
        summary[size] = {"cases": sum(lengths.values()), "initial_behavior_classes": len(family.starts),
                         "adaptive_lengths": dict(sorted(lengths.items())), "max_adaptive_rounds": max_rounds,
                         "preset_word": word, "preset_unresolved_pairs": potential}
    check_replay(grid.count, plan["census_cases"], "complete physical body census")
    return {**grid.summary(), "by_physical_size": summary}


def evidence(discovery_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(discovery_path, plan["task_discovery_sha256"])
    check_replay(source["study"], "task-discovery", "pinned reset-based baseline")
    check_replay(source["census"]["cases"], plan["census_cases"], "same exhaustive physical tables")
    return {"study": "task-live", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "task_discovery_sha256": plan["task_discovery_sha256"], "controls": controls(), "census": census(plan)}


def verify_task_live(stored, discovery_path):
    expected = read_json(canonical_json(evidence(discovery_path)))
    check_replay(stored, expected, "one-run self-model evidence")
    return expected["census"]["cases"]

"""Audit worst-case causal identification with an independent physical replay."""

from hashlib import sha256
from itertools import product
from pathlib import Path

from .causal_attribution import BINARY, REGIMES, attribution_body, identify, state_name
from .evidence import check_replay
from .framework_drift_study import load
from .reference_frame_study import compare_games, first_deadlines, map_set, recode_body
from .research_closure import belief_game
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "causal-attribution.json"
WITNESSES = {"held": (0, 1), "anchored": (1,)}


def reference_receipt(effect, environment, command):
    return 1 - environment if command == effect == 1 else environment


def reference_paths(regime, measurements):
    """Enumerate environments at every receipt and immediately after the final one."""
    for environment in product(BINARY, repeat=measurements + 1):
        if regime == "anchored" and environment[0] != 0:
            continue
        if regime == "held" and measurements and environment[0] != environment[1]:
            continue
        for effect in BINARY:
            yield effect, environment


def replay_word(body, regime, word):
    groups, traces = {}, []
    remaining = max(0, 2 - len(word)) if regime == "held" else 0
    for effect, environment in reference_paths(regime, len(word)):
        receipts = tuple(reference_receipt(effect, current, command) for command, current in zip(word, environment))
        possible = groups.setdefault(receipts, set())
        possible.add(state_name(effect, environment[-1], remaining))
        traces.append({"effect": effect, "environment": environment, "receipts": receipts})

    predicted = {(): body.initial}
    for command in word:
        predicted = {(*history, receipt): after for history, current in predicted.items()
                     for receipt, after in body.observation(current, command).items()}
    check_replay(predicted, {history: frozenset(actual) for history, actual in groups.items()},
                 "complete independently enumerated receipt classes")

    partitions = []
    for receipts, candidates in sorted(predicted.items()):
        effects = sorted({trace["effect"] for trace in traces if trace["receipts"] == receipts})
        answer = str(effects[0]) if len(effects) == 1 else None
        check_replay(body.readout(candidates), answer, "publish only when the body effect agrees")
        partitions.append({"receipts": receipts, "candidates": sorted(candidates), "effects": effects})
    return {"commands": word, "partitions": partitions, "physical_traces": traces}


def replay_synthesized(body, regime, minimum):
    records = []
    for effect, environment in reference_paths(regime, minimum):
        used = []

        def measure(command):
            check_replay(len(used) < minimum, True, "synthesized strategy respects the worst-case bound")
            receipt = reference_receipt(effect, environment[len(used)], command)
            used.append((command, receipt))
            return receipt

        answer, trace = identify(body, measure)
        check_replay(answer, str(effect), "synthesized strategy identifies the true effect")
        check_replay(trace, tuple(used), "every step comes from the physical receipt callback")
        records.append({"effect": effect, "environment": environment, "trace": trace, "answer": answer})
    check_replay(max(len(row["trace"]) for row in records), minimum, "a physical run attains the exact bound")
    return records


def free_obstruction(body, single_measurements):
    closed = []
    for command, replayed in enumerate(single_measurements):
        partitions = replayed["partitions"]
        check_replay([row["receipts"] for row in partitions], [(0,), (1,)], "either common receipt is possible")
        for row in partitions:
            receipt = row["receipts"][0]
            check_replay(row["candidates"], sorted(body.initial), "every command-receipt branch returns to ambiguity")
            check_replay(row["effects"], list(BINARY), "both body effects survive")
            env = [next(current for current in BINARY if reference_receipt(effect, current, command) == receipt)
                   for effect in BINARY]
            closed.append({"command": command, "receipt": receipt, "environments_by_effect": env,
                           "candidates_after": row["candidates"]})
    abstains = identify(body, lambda _: check_replay(True, False, "no guaranteed strategy may claim an effect"))
    check_replay(abstains, (None, ()), "runtime abstains on the unidentifiable regime")
    return closed


def verify_recoding(body, original, deadlines):
    recoded, states, receipts, answers, commands = recode_body(body)
    renamed = belief_game(recoded)
    mapping = {belief: frozenset(map_set(belief, states)) for belief in original[0]}
    check_replay(recoded.initial, mapping[body.initial], "initial alternatives are transported")
    for belief, renamed_belief in mapping.items():
        answer = body.readout(belief)
        check_replay(recoded.readout(renamed_belief), None if answer is None else answers[answer], "transported readout")
        for command, renamed_command in commands.items():
            branches = {receipts[receipt]: mapping[after] for receipt, after in body.observation(belief, command).items()}
            check_replay(recoded.observation(renamed_belief, renamed_command), branches, "transported receipt branches")
    compare_games(original, renamed, mapping, commands)
    check_replay(first_deadlines(renamed[0], renamed[1]), {mapping[belief]: rank for belief, rank in deadlines.items()},
                 "exact deadlines survive relabeling")


def study_regime(regime, expected):
    body = attribution_body(regime)
    game = belief_game(body)
    deadlines = first_deadlines(game[0], game[1])
    minimum = deadlines.get(body.initial)
    check_replay(minimum, expected, "preregistered worst-case measurement count")
    verify_recoding(body, game, deadlines)

    zero = replay_word(body, regime, ())
    check_replay(zero["partitions"][0]["effects"], list(BINARY), "no regime already knows the effect")
    singles = [replay_word(body, regime, (command,)) for command in BINARY]
    single_success = [all(len(row["effects"]) == 1 for row in study["partitions"]) for study in singles]
    check_replay(single_success, [False, regime == "anchored"], "complete one-measurement lower bound")
    summary = {"minimum_measurements": minimum, "zero_measurements": zero, "single_measurements": singles}
    if minimum is None:
        return {**summary, "ambiguity_closure": free_obstruction(body, singles)}

    witness = replay_word(body, regime, WITNESSES[regime])
    check_replay(len(witness["commands"]), minimum, "prescribed strategy attains the lower bound")
    check_replay(all(len(row["effects"]) == 1 for row in witness["partitions"]), True, "every prescribed history identifies")
    return {**summary, "witness": witness, "synthesized_runs": replay_synthesized(body, regime, minimum)}


def control_cases():
    held = attribution_body("held")
    repeated = [replay_word(held, "held", (command, command)) for command in BINARY]
    for result in repeated:
        check_replay(all(row["effects"] == list(BINARY) for row in result["partitions"]), True,
                     "repeating a command does not break ambiguity even under the hold")

    environment = (0, 1, 0)
    commands = WITNESSES["held"]
    receipts = tuple(reference_receipt(0, current, command) for current, command in zip(environment, commands))
    check_replay((0, environment) in tuple(reference_paths("free", len(commands))), True, "broken hold is physically possible")
    check_replay((0, environment) in tuple(reference_paths("held", len(commands))), False, "hypothesis violates the claimed hold")
    good = replay_word(held, "held", commands)
    aliases = [trace for trace in good["physical_traces"] if trace["receipts"] == receipts]
    check_replay(sorted({trace["effect"] for trace in aliases}), [1], "the very same receipts are legal for a different effect")
    samples = iter(environment[:len(commands)])
    reported, trace = identify(held, lambda command: reference_receipt(0, next(samples), command))
    check_replay(reported, "1", "the declared hold cannot detect this physical violation")
    return {"repeated_commands": repeated, "silently_broken_hold": {
        "commands": commands, "receipts": receipts, "true_effect": 0, "environment": environment,
        "incorrect_difference": receipts[0] ^ receipts[1], "compliant_aliases": aliases,
        "synthesized_trace_under_violation": trace, "incorrect_report": reported,
    }}


def evidence(reference_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(reference_path, plan["reference_frame_sha256"])
    check_replay(source["study"], "reference-frame", "pinned mixed-receipt baseline")
    expected = plan["expected_minimum_measurements"]
    cases = {regime: study_regime(regime, expected[regime]) for regime in REGIMES}
    return {"study": "causal-attribution", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "reference_frame_sha256": plan["reference_frame_sha256"], "regimes": cases, "controls": control_cases()}


def verify_causal_attribution(stored, reference_path):
    expected = read_json(canonical_json(evidence(reference_path)))
    check_replay(stored, expected, "minimum intervention evidence")
    return {regime: stored["regimes"][regime]["minimum_measurements"] for regime in REGIMES}

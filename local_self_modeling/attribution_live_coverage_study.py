"""Compile a one-run calibration word for an unlabelled, strongly connected selector."""

from collections import Counter
from hashlib import sha256
from itertools import count, product
from pathlib import Path

from .attribution_blind_coverage_study import (
    CLEAN, Selector, aggregate, classify_reference, deployment, isolating_routing, output_row, reference_records,
)
from .attribution_calibration_study import SAFE, UNSAFE, classify, learned_table, observation
from .attribution_coverage_study import CONTROLS, MOVES
from .attribution_latch_study import RECEIPTS
from .attribution_memory_study import WORLDS
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "attribution-live-coverage.json"


def reachable(routing, entry):
    seen, pending = {entry}, [entry]
    while pending:
        for target in routing[pending.pop()]:
            if target not in seen:
                seen.add(target)
                pending.append(target)
    return seen


def routing_domain(size):
    rows = tuple(product(range(size), repeat=len(MOVES)))
    return tuple(routing for routing in product(rows, repeat=size)
                 if all(len(reachable(routing, entry)) == size for entry in range(size)))


def walk(routing, word, entry=0):
    modes = [entry]
    for command in word:
        modes.append(routing[modes[-1]][command])
    return modes


def covers(routing, word):
    mode, visited = 0, 1
    complete = (1 << len(routing)) - 1
    for command in word:
        mode = routing[mode][command]
        visited |= 1 << mode
        if visited == complete:
            return True
    return visited == complete


def shortest_word(domain):
    blockers = {}
    for length in count():
        for word in product(MOVES, repeat=length):
            if any(not covers(routing, word) for routing in blockers):
                continue
            counterexample = next((routing for routing in domain if not covers(routing, word)), None)
            if counterexample is None:
                return word, tuple(blockers)
            blockers[counterexample] = None


def verify_shortest(domain, word, blockers):
    successes, failures = EvidenceDigest(), EvidenceDigest()
    check_replay(set(blockers) <= set(domain), True, "each lower-bound witness belongs to the admitted family")
    for routing in domain:
        for entry in range(len(routing)):
            modes = walk(routing, word, entry)
            check_replay(set(modes), set(range(len(routing))), "one fixed word physically visits every mode from every entry")
            successes.record([routing, entry, modes])
    for length in range(len(word)):
        for shorter in product(MOVES, repeat=length):
            blocker = next((index for index, routing in enumerate(blockers)
                            if len(set(walk(routing, shorter))) < len(routing)), None)
            check_replay(blocker is not None, True, "every shorter word has a literal missed-mode witness")
            failures.record([shorter, blocker])
    return {"word": word, "physical_coverage": successes.summary(), "excluded_words": failures.summary(), "blockers": blockers}


def verify_private_graph(secret):
    routing = isolating_routing(secret, absorbing_mismatch=False)
    depth = len(secret)
    check_replay(all(len(reachable(routing, entry)) == len(routing) for entry in range(len(routing))), True,
                 "the hidden-word alternative remains strongly connected")
    initial = (0, (), False)
    seen, pending = {initial}, [initial]
    while pending:
        mode, suffix, matched = pending.pop()
        if mode == depth:
            check_replay(matched, True, "a visit to the final mode requires the private contiguous word")
        for command in MOVES:
            tail = (*suffix, command)
            state = (routing[mode][command], tail[1:] if len(tail) == depth else tail, matched or tail == secret)
            if state not in seen:
                seen.add(state)
                pending.append(state)
    return routing


def exact_words(sizes):
    domains, words, facts = {}, {}, []
    domain = ()
    for size in sizes:
        domains[size] = routing_domain(size)
        domain += domains[size]
        word, blockers = shortest_word(domain)
        words[size] = word
        depth = size - 1
        private = tuple(verify_private_graph(secret) for secret in product(MOVES, repeat=depth)) if depth else ()
        substring_bound = len(private) + size - 2 if depth else 0
        check_replay(len(word) >= substring_bound, True, "the optimum respects the private-substring lower bound")
        facts.append({"bound": size, "new_routings": len(domains[size]), "domain": len(domain),
                      "minimum_moves": len(word), "substring_lower_bound": substring_bound, "private_routings": private,
                      **verify_shortest(domain, word, blockers)})
    return domains, words, facts


def survey(word, *, move, sample):
    rows = []
    for before_move in (None, *word):
        if before_move is not None:
            move(before_move)
        rows.append(tuple(observation(before, after, (receipt,))
                          for before, after, receipt in (sample(i) for i in range(len(CONTROLS)))))
    return tuple(rows)


def run_survey(routing, outputs, word, world):
    selector = Selector(routing, outputs, world)
    rows = survey(word, move=selector.move, sample=selector.sample)
    return aggregate(rows), rows, selector.world


def calibrated_census(domains, words, sizes):
    digest, facts = EvidenceDigest(), []
    bound = max(sizes)
    for size in sizes:
        counts = Counter()
        for routing in domains[size]:
            for varied in product(RECEIPTS, repeat=size):
                outputs = tuple(output_row(receipt) for receipt in varied)
                records, rows, _ = run_survey(routing, outputs, words[bound], WORLDS[0])
                expected = reference_records(outputs, set(range(size)))
                verdict = classify(records)
                check_replay(records, expected, "a single blind run obtains all reachable receipt supports")
                check_replay(verdict, classify_reference(expected), "continuous calibration agrees with the full-domain gate")
                counts[verdict] += 1
                digest.record([routing, varied, verdict, rows])
        facts.append({"size": size, SAFE: counts[SAFE], UNSAFE: counts[UNSAFE]})
    return {**digest.summary(), "by_size": facts}


def physical_controls(word):
    routing = ((1, 0), (2, 1), (0, 2))
    safe_row = ("", "b", "a", "b")
    checks = {}
    for name, outputs, expected in (
        ("learned_swapped_meaning", (safe_row,) * 3, SAFE),
        ("late_silent_odd", (CLEAN, CLEAN, output_row("")), UNSAFE),
        ("late_shared_receipt", (CLEAN, CLEAN, output_row("b")), UNSAFE),
    ):
        runs = []
        for old in WORLDS:
            records, rows, after = run_survey(routing, outputs, word, old)
            check_replay(classify(records), expected, "the continuous physical survey classifies the controlled receipt rule")
            row = {"old": old, "rows": rows, "terminal_body": after}
            if expected == SAFE:
                table = learned_table(records)
                check_replay(table, (0, 1, 1, 0), "the deployed meaning was acquired from physical phase probes")
                row.update(table=table, deployment=deployment(routing, outputs, table, after))
            runs.append(row)
        checks[name] = {"output_rows": outputs, "verdict": expected, "runs": runs}
    return checks


def irreversible_choice():
    safe = (CLEAN,) * 3
    poisoned = (CLEAN, output_row(""), CLEAN)
    rows = []
    for first_move in MOVES:
        routing = ((2, 1), (2, 2), (2, 2)) if first_move == 0 else ((1, 2), (2, 2), (2, 2))
        check_replay(walk(routing, (1 - first_move, 0)), [0, 1, 2], "the known routing can cover everything in one run")
        check_replay(reachable(routing, routing[0][first_move]), {2}, "the wrong move permanently erases access to the omitted mode")
        check_replay(classify_reference(reference_records(safe, {0, 1, 2})), SAFE, "the full clean rule is safe")
        check_replay(classify_reference(reference_records(poisoned, {0, 1, 2})), UNSAFE, "the omitted mode can change full-scope safety")
        runs = []
        for old in WORLDS:
            for suffix in product(MOVES, repeat=3):
                word = (first_move, *suffix)
                normal = run_survey(routing, safe, word, old)
                check_replay(run_survey(routing, poisoned, word, old), normal,
                             "neither protected measurements nor ongoing receipts expose the erased branch")
                runs.append([old, word, normal])
        rows.append({"blocked_first_move": first_move, "routing": routing, "replays": runs})
    return {"safe_rows": safe, "poisoned_rows": poisoned, "cases": rows}


def evidence(blind_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(blind_path, plan["attribution_blind_coverage_sha256"])
    check_replay(source["study"], "attribution-blind-coverage", "pinned reset-based baseline")
    domains, words, facts = exact_words(plan["exact_sizes"])
    sizes = plan["receipt_census_sizes"]
    census = calibrated_census(domains, words, sizes)
    check_replay(census["cases"], sum(len(domains[size]) * len(RECEIPTS) ** size for size in sizes),
                 "every strongly connected calibration table is represented")
    return {"study": "attribution-live-coverage", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "shortest_words": facts, "census": census, "physical_controls": physical_controls(words[max(sizes)]),
            "irreversible_choice": irreversible_choice()}


def verify_attribution_live_coverage(stored, blind_path):
    expected = read_json(canonical_json(evidence(blind_path)))
    check_replay(stored, expected, "continuous calibration without any return operation")
    return expected["census"]["cases"]

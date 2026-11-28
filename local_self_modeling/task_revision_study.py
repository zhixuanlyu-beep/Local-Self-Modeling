"""Audit what the observer can know now, even when the real body has settled."""

from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .task_passive import backward_reachable, reverse_edges
from .task_revision import BodyState, HOLD, RevisionContract, RevisionObserver, analyze_revision, observation_product
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "task-revision.json"


def raw_steps(contract, state):
    phase, remaining, mode = state
    command = contract.schedule[phase]
    receipt = contract.profiles[mode][command]
    following = (phase + 1) % len(contract.schedule)
    choices = [HOLD]
    if remaining == 0 and contract.visibility != "static":
        choices.extend(range(len(contract.profiles)))
    for write in choices:
        if write < 0:
            successor = BodyState(following, remaining - (remaining > 0), mode)
        else:
            successor = BodyState(following, contract.gap, write)
        notice = {"static": HOLD, "silent": HOLD, "marker": int(write >= 0), "value": write}[contract.visibility]
        yield write, (command, receipt, notice), successor


def reference_tick(contract, node, signal, after):
    _, belief = node
    compatible = {target for candidate in belief for _, seen, target in raw_steps(contract, candidate) if seen == signal}
    check_replay(after in compatible, True, "true body is compatible with its receipt")
    return after, tuple(sorted(compatible))


def reference_product(contract):
    initial = tuple(BodyState(0, 0, mode) for mode in range(len(contract.profiles)))
    pending = [(actual, initial) for actual in initial]
    seen, graph = set(pending), {}
    for node in pending:
        actual, _ = node
        edges = []
        for write, observation, successor in raw_steps(contract, actual):
            after = reference_tick(contract, node, observation, successor)
            edges.append((write, after))
            if after not in seen:
                seen.add(after)
                pending.append(after)
        graph[node] = tuple(edges)
    return graph


def is_ambiguous(node):
    return len({state.mode for state in node[1]}) > 1


def reference_bounds(graph, quiet):
    if quiet:
        graph = {node: [(write, after) for write, after in edges if write == HOLD] for node, edges in graph.items()}
    ambiguous = {node for node in graph if is_ambiguous(node)}
    reverse = reverse_edges(graph)
    durable = True
    for node in ambiguous:
        returns = backward_reachable(reverse, (node,), graph)
        if any(after in returns for _, after in graph[node]):
            durable = False
            break

    depth, current = 0, ambiguous
    while current:
        remaining = {node for node in current if any(after in current for _, after in graph[node])}
        if current == remaining:
            return durable, None
        depth += 1
        current = remaining
    return durable, depth


def verify_witness(contract, bounds, witness, *, blackout, quiet):
    maximum = bounds["max_blackout"]
    if witness is None:
        check_replay(maximum == 0 if blackout else bounds["eventual_always_known"], True, "missing witness is justified")
        return
    initial = tuple(BodyState(0, 0, mode) for mode in range(len(contract.profiles)))
    node = initial[witness["initial_mode"]], initial
    observer = RevisionObserver(contract)

    def advance(write):
        nonlocal node
        choices = {code: (signal, after) for code, signal, after in raw_steps(contract, node[0])}
        check_replay(write in choices, True, "witness uses a legal physical write")
        signal, after = choices[write]
        node = reference_tick(contract, node, signal, after)
        prediction = observer.observe(signal)
        expected = None if is_ambiguous(node) else contract.profiles[after.mode]
        check_replay(observer.belief, node[1], "runtime observer retains the exact compatible set")
        check_replay(prediction, expected, "runtime does not publish a stale profile")

    for write in witness["prefix"]:
        advance(write)
    check_replay(is_ambiguous(node), True, "witness reaches a blackout boundary")
    anchor = node
    repeat = "loop" in witness
    suffix = witness["loop" if repeat else "tail"]
    if quiet:
        check_replay(all(write == HOLD for write in suffix), True, "counterexample continues with no actual writes")
    for write in suffix:
        advance(write)
        if blackout:
            check_replay(is_ambiguous(node), True, "blackout has no intervening known profile")
    if repeat:
        check_replay(bool(suffix) and node == anchor, True, "the physical and observer states repeat")
    else:
        check_replay(len(suffix) + 1, maximum, "maximum continuous blackout is attained")


def checked(contract):
    verdict = analyze_revision(contract)
    graph = reference_product(contract)
    check_replay(observation_product(contract)[1], graph, "all reachable physical-belief edges agree")
    check_replay(verdict["reachable_pairs"], len(graph), "independent reachable physical-belief pairs")
    for quiet, name in ((False, "any_run"), (True, "after_last_write")):
        result = verdict[name]
        check_replay((result["eventual_always_known"], result["max_blackout"]), reference_bounds(graph, quiet),
                     "independent recurrence and blackout bounds")
        verify_witness(contract, result, result["durability_failure"], blackout=False, quiet=quiet)
        verify_witness(contract, result, result["blackout_witness"], blackout=True, quiet=quiet)
    return verdict


def signature(result):
    return tuple((result[name]["eventual_always_known"], result[name]["max_blackout"])
                 for name in ("any_run", "after_last_write"))


def fixture_cases(plan):
    profiles = ((0, 0), (0, 1))
    examples = (
        ("static", (1,), 0, "static", ((True, 1), (True, 1))),
        ("silent_unlimited", (1,), 0, "silent", ((False, None), (False, None))),
        ("marker_unlimited", (1,), 0, "marker", ((False, None), (True, 1))),
        ("marker_guarded", (1,), 1, "marker", ((False, 2), (True, 1))),
        ("value_visible", (1,), 0, "value", ((True, 1), (True, 1))),
        ("scheduled_reacquisition", (0, 1), 2, "marker", ((False, 4), (True, 2))),
        ("permanent_blindness", (0,), 0, "static", ((False, None), (False, None))),
        ("silent_guarded", (1,), 1, "silent", ((False, None), (False, None))),
    )
    fixtures = {}
    for name, schedule, gap, arm, expected in examples:
        contract = RevisionContract(profiles, schedule, gap, arm)
        actual = checked(contract)
        check_replay(signature(actual), expected, f"preregistered contrast {name}")
        fixtures[name] = {"profiles": profiles, "schedule": schedule, "gap": gap, "visibility": arm, **actual}
    check_replay(list(fixtures), plan["fixtures"], "preregistered change and sensing controls")
    return fixtures


def audit_visibility(contracts, verdicts):
    reference = contracts[0]
    for phase, remaining, mode in product(range(len(reference.schedule)), range(reference.gap + 1), range(len(reference.profiles))):
        state = BodyState(phase, remaining, mode)
        physical = tuple(reference.physical_steps(state))
        for contract in contracts[1:]:
            check_replay(tuple(contract.physical_steps(state)), physical, "only visibility changes across observation arms")
    for earlier, later in zip(verdicts, verdicts[1:]):
        for (old_known, old_bound), (new_known, new_bound) in zip(signature(earlier), signature(later)):
            check_replay(not old_known or new_known, True, "adding evidence preserves durability")
            check_replay(old_bound is None or (new_bound is not None and new_bound <= old_bound), True,
                         "adding evidence cannot lengthen a blackout")


def profile_schedules(plan):
    profiles = tuple(product(range(2), repeat=2))
    schedules = tuple(schedule for length in plan["schedule_lengths"] for schedule in product(range(2), repeat=length))
    return product(combinations(profiles, 2), schedules)


def census(plan):
    grid, counters, maxima = EvidenceDigest(), {}, {}

    def record(contract, verdict):
        visibility = contract.visibility
        counts = counters.setdefault(visibility, Counter())
        largest = maxima.setdefault(visibility, {"any_run": None, "after_last_write": None})
        counts["cases"] += 1
        for name in largest:
            bounds = verdict[name]
            counts[f"{name}_durable"] += bounds["eventual_always_known"]
            maximum = bounds["max_blackout"]
            counts[f"{name}_bounded"] += maximum is not None
            if maximum is not None:
                largest[name] = maximum if largest[name] is None else max(largest[name], maximum)
        grid.record([contract.profiles, contract.schedule, contract.gap, visibility, verdict])

    for profile_pair, schedule in profile_schedules(plan):
        static = RevisionContract(profile_pair, schedule, 0, "static")
        distinguishes = any(profile_pair[0][command] != profile_pair[1][command] for command in schedule)
        unchanged = checked(static)
        check_replay(unchanged["any_run"]["eventual_always_known"], distinguishes,
                     "static schedules learn exactly when they contain a distinguishing command")
        record(static, unchanged)
        for gap in plan["write_gaps"]:
            contracts = [RevisionContract(profile_pair, schedule, gap, arm) for arm in plan["observation_arms"]]
            verdicts = [checked(contract) for contract in contracts]
            audit_visibility(contracts, verdicts)
            for contract, verdict in zip(contracts, verdicts):
                if contract.visibility == "value":
                    check_replay(verdict["any_run"]["eventual_always_known"], distinguishes,
                                 "visible writes preserve knowledge once the initial profiles can be distinguished")
                record(contract, verdict)
    check_replay(grid.count, plan["census_cases"], "complete rewrite and observation matrix")
    return {**grid.summary(), "by_visibility": counters, "largest_finite_blackout": maxima}


def evidence(passive_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(passive_path, plan["task_passive_sha256"])
    check_replay(source["study"], "task-passive", "pinned static passive baseline")
    return {"study": "task-revision", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "task_passive_sha256": plan["task_passive_sha256"], "fixtures": fixture_cases(plan), "census": census(plan)}


def verify_task_revision(stored, passive_path):
    expected = read_json(canonical_json(evidence(passive_path)))
    check_replay(stored, expected, "self-model durability and revision evidence")
    return expected["census"]["cases"]

"""Generate receipt coverage by navigating a local selector with unknown routing."""

from collections import Counter, deque
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

from .attribution_calibration_study import SAFE, UNKNOWN, UNSAFE, classify, in_physical_order, learned_table, observation
from .attribution_latch_study import ALLOWED, BATCH_SIZES, RECEIPTS, physical_paths, receipt_phases, replay, transitions
from .attribution_memory_study import WORLDS, probe
from .diagnosis import rank_graph
from .evidence import check_replay
from .framework_drift_study import load
from .framework_noise_study import EvidenceDigest
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "attribution-coverage.json"
MODES = (0, 1, 2)
MOVES = (0, 1)
RETURN = 2
ALL = (1 << len(MODES)) - 1
ROUTINGS = tuple(product(MODES, repeat=len(MODES) * len(MOVES)))
CONTROLS = (2, 3, 0, 1)
CLEAN = (("", "a", "", "a"), ("b", "a", "", "a"), ("", "a", "b", "a"))


def advance(routing, mode, command, entry):
    return entry if command == RETURN else routing[2 * mode + command]


def reachable(routing, start):
    modes, pending = {start}, [start]
    while pending:
        here = pending.pop()
        for command in MOVES:
            target = advance(routing, here, command, start)
            if target not in modes:
                modes.add(target)
                pending.append(target)
    return modes


@lru_cache(maxsize=None)
def shortest_walk(routing, here, visited):
    pending = deque([(here, visited, ())])
    seen = {(here, visited)}
    while pending:
        here, visited, path = pending.popleft()
        if visited == ALL:
            return path
        for command in MOVES:
            target = advance(routing, here, command, here)
            state = (target, visited | (1 << target))
            if state not in seen:
                seen.add(state)
                pending.append((*state, (*path, command)))
    return None


def navigate(routing, entry, commands):
    here, trace = entry, []
    for command in commands:
        here = advance(routing, here, command, entry)
        trace.append((command, here))
    return trace


def first_visits(entry, trace):
    return tuple(dict.fromkeys((entry, *(target for _, target in trace))))


def explore(entry, request_move):
    """Use the return command and discovered edges to reach sites of untried moves."""
    here, trace = entry, []
    paths = {entry: ()}
    edges = {}

    def move(command):
        nonlocal here
        here = request_move(command)
        trace.append((command, here))

    while len(paths) < len(MODES):
        untried = [(source, command) for source in paths for command in MOVES if (source, command) not in edges]
        if not untried:
            break
        source, command = next((edge for edge in untried if edge[0] == here), untried[0])
        if source != here:
            move(RETURN)
            for along in paths[source]:
                expected = edges[here, along]
                move(along)
                check_replay(here, expected, "the return route reuses a physically observed edge")
        move(command)
        edges[source, command] = here
        paths.setdefault(here, (*paths[source], command))
    return trace, edges


def return_trace(routing, entry):
    actual = entry

    def request_move(command):
        nonlocal actual
        actual = advance(routing, actual, command, entry)
        return actual

    trace, edges = explore(entry, request_move)
    sampled = set(first_visits(entry, trace))
    check_replay(trace, navigate(routing, entry, (command for command, _ in trace)), "local return exploration physically replays")
    if len(sampled) < len(MODES):
        check_replay(set(edges), set(product(sampled, MOVES)), "the partial exploration has tested every outgoing move")
        check_replay(set(edges.values()) <= sampled, True, "no unvisited mode leaves the tested closure")
    return trace


def observation_game(prior, entry=0, *, can_return=False):
    root = entry, 1 << entry, prior
    game, pending = {}, [root]
    commands = (*MOVES, RETURN) if can_return else MOVES
    while pending:
        state = pending.pop()
        if state in game:
            continue
        here, visited, possible = state
        rows = []
        if visited != ALL:
            for command in commands:
                by_target = {}
                for design in possible:
                    target = advance(ROUTINGS[design], here, command, entry)
                    by_target.setdefault(target, []).append(design)
                branches = {target: (target, visited | (1 << target), tuple(designs))
                            for target, designs in by_target.items()}
                rows.append(branches)
                pending.extend(branches.values())
        game[state] = tuple(rows)
    ranks, choices = rank_graph(game, lambda state: state[1] == ALL)
    return root, game, ranks, choices


def pair_bound(left, right):
    """Until the first differing receipt, both routings share a single move history."""
    pending, seen = deque([(0, 1, 0)]), {(0, 1)}
    best = None
    while pending:
        here, visited, distance = pending.popleft()
        if visited == ALL:
            best = distance if best is None else min(best, distance)
            continue
        for command in MOVES:
            a, b = advance(left, here, command, 0), advance(right, here, command, 0)
            if a != b:
                path_a = shortest_walk(left, a, visited | (1 << a))
                path_b = shortest_walk(right, b, visited | (1 << b))
                if path_a is not None and path_b is not None:
                    cost = distance + 1 + max(len(path_a), len(path_b))
                    best = cost if best is None else min(best, cost)
            elif (state := (a, visited | (1 << a))) not in seen:
                seen.add(state)
                pending.append((*state, distance + 1))
    return best


def policy_evidence(prior, *, can_return):
    root, game, ranks, choices = observation_game(prior, can_return=can_return)
    for state, rows in game.items():
        options = [1 + max(ranks[after] for after in branches.values())
                   for branches in rows if all(after in ranks for after in branches.values())]
        expected = 0 if state[1] == ALL else min(options, default=None)
        check_replay(ranks.get(state), expected, "every observation state has a tight rank or blocking branch")
    digest, peak = EvidenceDigest(), 0
    if root in ranks:
        for design in prior:
            state, actual, trace = root, 0, []
            while ranks[state]:
                command = choices[state]
                actual = advance(ROUTINGS[design], actual, command, 0)
                state = game[state][command][actual]
                trace.append((command, actual))
            check_replay(set(first_visits(0, trace)), set(MODES), "the synthesized observation-only policy visits the catalogue")
            peak = max(peak, len(trace))
            digest.record([design, trace])
        check_replay(peak, ranks[root], "actual traces attain the worst-case navigation rank")
    return {"rank": ranks.get(root), "observation_states": len(game), "replays": digest.summary()}


def replace_receipt(table, mode, control, receipt):
    return tuple(tuple(receipt if (i, j) == (mode, control) else old for j, old in enumerate(row))
                 for i, row in enumerate(table))


def calibrate(table, visited, world):
    records, trace = [None] * len(CONTROLS), []
    for mode in visited:
        for control, count in enumerate(CONTROLS):
            receipt = table[mode][control]
            before = probe(world, 1)
            path = next(iter(physical_paths(world, count).values()))
            world = path[-1]
            phase, support = observation(before, probe(world, 1), (receipt,))
            previous = records[control]
            if previous is not None:
                check_replay(phase, previous[0], "the same opaque control preserves its measured phase across modes")
                support = tuple(sorted(set(previous[1]) | set(support)))
            records[control] = phase, support
            trace.append((mode, control, receipt, before, probe(world, 1), path))
    verdict = classify(records)
    if verdict == SAFE and len(visited) < len(MODES):
        verdict = UNKNOWN
    return verdict, tuple(records), trace


def incomplete_witness(visited):
    mode = next(mode for mode in MODES if mode not in visited)
    modified = replace_receipt(CLEAN, mode, 1, "")
    traces = []
    for old in WORLDS:
        good, bad = calibrate(CLEAN, visited, old), calibrate(modified, visited, old)
        check_replay(bad, good, "unseen receipt substitution leaves the entire physical calibration identical")
        check_replay(good[0], UNKNOWN, "a partial calibration does not authorize deployment")
        check_replay(calibrate(modified, MODES, old)[0], UNSAFE,
                     "deployment from the omitted mode can silently flip the total")
        traces.append(good[2])
    return {"omitted_mode": mode, "counterfactual_receipts": modified, "observed_calibrations": traces}


def calibration_controls(visited):
    rows = []
    for name, table, expected in (
        ("safe", CLEAN, SAFE),
        ("silent_odd", replace_receipt(CLEAN, 2, 1, ""), UNSAFE),
        ("shared_receipt", replace_receipt(CLEAN, 1, 0, "a"), UNSAFE),
    ):
        runs = [calibrate(table, visited, old) for old in WORLDS]
        result, records, _ = runs[0]
        check_replay({(verdict, measured) for verdict, measured, _ in runs}, {(expected, records)},
                     "the complete survey reaches the same decision in every initial body")
        channel = in_physical_order(CONTROLS, tuple(support for _, support in records))
        check_replay(receipt_phases(channel) is not None, result == SAFE, "reconstructed rows agree with the receipt criterion")
        actions = replay(transitions(channel), learned_table(records)) if result == SAFE else []
        if actions:
            for _, _, trace in runs:
                _, _, _, _, total, path = trace[-1]
                initial = {row["memory"] for row in actions if row["old"] == path[-1] and not row["history"]}
                check_replay(initial, {total}, "the latest survey probe directly initializes the learned latch")
        rows.append({"case": name, "classification": result, "rows": records,
                     "traces": [trace for _, _, trace in runs], "deployment": actions})
    return rows


def routing_census():
    digest, counts, visits = EvidenceDigest(), Counter(), Counter()
    coverable, accessible, fixtures = [], [], {}
    for design, routing in enumerate(ROUTINGS):
        closure = {here: reachable(routing, here) for here in MODES}
        comparable = all(a in closure[b] or b in closure[a] for a, b in combinations(MODES, 2))
        for entry in MODES:
            all_reachable = len(closure[entry]) == len(MODES)
            route = shortest_walk(routing, entry, 1 << entry)
            check_replay(route is not None, all_reachable and comparable, "physical one-run coverage is equivalent to the chain criterion")
            category = "single_walk" if route is not None else "fork" if all_reachable else "unreachable"
            counts[category] += 1
            if entry == 0 and all_reachable:
                accessible.append(design)
                if route is not None:
                    coverable.append(design)
            if route is not None:
                check_replay(set(first_visits(entry, navigate(routing, entry, route))), set(MODES), "shortest physical walk visits every mode")
            trace = return_trace(routing, entry)
            visited = first_visits(entry, trace)
            check_replay(set(visited), closure[entry], "return exploration covers exactly the physically reachable subset")
            visits[len(trace)] += 1
            if all_reachable:
                checks = calibration_controls(visited)
                detail = {"deployments": checks}
            else:
                detail = {"obstruction": incomplete_witness(visited)}
            digest.record([routing, entry, category, route, trace, detail])
            if category not in fixtures:
                fixtures[category] = {"routing": routing, "entry": entry, "walk": route, "return_trace": trace, **detail}
    return {**digest.summary(), "counts": dict(counts), "return_moves": sorted(visits.items()), "fixtures": fixtures}, tuple(coverable), tuple(accessible)


def unknown_routings(coverable, accessible):
    digest, counts = EvidenceDigest(), Counter()
    for left, right in combinations(coverable, 2):
        expected = pair_bound(ROUTINGS[left], ROUTINGS[right])
        root, _, ranks, _ = observation_game((left, right))
        check_replay(ranks.get(root), expected, "literal observation game agrees with the first-divergence bound")
        counts["blocked" if expected is None else "coverable"] += 1
        digest.record([left, right, expected])
    trap = tuple(sorted(ROUTINGS.index(routing) for routing in ((1, 2, 2, 2, 2, 2), (2, 1, 2, 2, 2, 2))))
    without_return = policy_evidence(trap, can_return=False)
    with_return = policy_evidence(trap, can_return=True)
    check_replay((without_return["rank"], with_return["rank"]), (None, 3), "the first-move trap is repaired by local return")
    return {"pairs": {**digest.summary(), "counts": dict(counts)},
            "trap": {"routings": [ROUTINGS[index] for index in trap], "without_return": without_return, "with_return": with_return},
            "individually_coverable_prior": policy_evidence(coverable, can_return=False),
            "all_accessible_prior_with_return": policy_evidence(accessible, can_return=True)}


def compatible_supports():
    words = Counter(tuple(sorted(set(word))) for word in product(RECEIPTS, repeat=len(MODES)))
    totals = Counter()
    for channel in product(ALLOWED, repeat=len(BATCH_SIZES)):
        weight = 1
        for support in channel:
            weight *= words[support]
        totals["all_mode_tables"] += weight
        totals["all_support_tables"] += 1
        if receipt_phases(channel) is not None:
            totals["safe_mode_tables"] += weight
            totals["safe_support_tables"] += 1
    check_replay(totals["all_mode_tables"], len(RECEIPTS) ** (len(MODES) * len(BATCH_SIZES)), "every deterministic receipt table is represented")
    return dict(totals)


def evidence(calibration_path):
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    source = load(calibration_path, plan["attribution_calibration_sha256"])
    check_replay(source["study"], "attribution-calibration", "pinned external coverage baseline")
    check_replay((len(MODES), len(MOVES), len(ROUTINGS)), (plan["modes"], plan["moves"], plan["routing_tables"]), "selector domain")
    physical, coverable, accessible = routing_census()
    check_replay(physical["cases"], plan["routing_tables"] * plan["entry_modes"], "every table at every entry")
    supports = compatible_supports()
    assignments, remainder = divmod(source["profiles"]["cases"], supports["all_support_tables"])
    check_replay(remainder, 0, "the baseline enumerates the same support domain for each parity assignment")
    check_replay(supports["safe_support_tables"] * assignments, source["profiles"]["counts"][SAFE],
                 "returns recover the previous calibration support domain")
    return {"study": "attribution-coverage", "version": plan["version"], "plan_sha256": sha256(raw).hexdigest(),
            "physical": physical, "unknown_routings": unknown_routings(coverable, accessible), "receipt_tables": supports}


def verify_attribution_coverage(stored, calibration_path):
    expected = read_json(canonical_json(evidence(calibration_path)))
    check_replay(stored, expected, "coverage by local navigation and return")
    return expected["physical"]["cases"]

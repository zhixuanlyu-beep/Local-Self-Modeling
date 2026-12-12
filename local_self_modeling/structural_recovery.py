"""Operating trials after body changes, with four finite retention policies."""

from functools import lru_cache

from . import framework_reference as reference
from .evidence import check_replay
from .formation_barriers import source_archive
from .framework import BITS, CONTEXTS, SLOTS, BodyEpisode, acquire, assemble
from .joint_emergence import command, protocol

SITE_COUNT = 4096
FLIPS = tuple(1 << position for position in range(12))
POLICIES = ("reset", "retain", "retain_history", "recall")
PROFILES = {"standard": "standard", "actuator0_inverted": "standard", "swapped": "standard",
            "observation_inverted": "standard", "blocked": "blocked"}


class RevisedBody(BodyEpisode):
    def __init__(self, law, context):
        super().__init__(PROFILES[law], context)
        self.law = law

    def _read_phase(self, socket, phase):
        sample = super()._read_phase(socket, phase)
        return sample ^ (self.law == "observation_inverted" and socket == 0)

    def act(self, route):
        # Physical changes affect command response, while probes retain the stated observation law.
        return super().act(route ^ self.offset(self._effect, self.actuator, self.law))

    @staticmethod
    def offset(effects, actuator, law):
        if law == "actuator0_inverted":
            return int(actuator == 0)
        if law == "swapped":
            return effects[0] ^ effects[1]
        return 0


@lru_cache(maxsize=SITE_COUNT)
def wiring(base, site):
    return assemble((base + site) // 16, SLOTS)


def physical(base, site, law, context):
    body = RevisedBody(law, context)
    signal = acquire(wiring(base, site), body, BITS)
    goal = body.reveal(signal)
    return body.act(command(site % 16, signal.bit, goal)).successful


def independent(base, site, law, context):
    coding = (base + site) // 16
    profile = PROFILES[law]
    observed = context
    if law == "observation_inverted":
        observed = (1 - context[0], 1 - context[1], *context[2:])
    bit, _ = reference.course(profile, coding, observed)
    actuator, goal = context[2:]
    actual = context[1 - actuator] if law == "swapped" else context[actuator]
    actual ^= law == "actuator0_inverted" and actuator == 0
    return (actual + (site % 16 // 2**(2 * bit + goal)) % 2) % 2 == goal


def search(start, receipt, priority, known):
    """Score only visited structures, then visit neighbors with a local DFS cursor."""
    order = tuple(dict.fromkeys((*priority, *FLIPS)))
    path = [(start, 0, iter(order))]
    seen = {start}
    history = []
    scores = {}
    while path:
        site, arrived, edits = path[-1]
        if site not in scores:
            scores[site] = known[site] if site in known else receipt(site)
            history.append([site, scores[site], site in known])
        if scores[site] == 16:
            used = tuple(mask for (parent, _, _), (child, mask, _) in zip(path, path[1:])
                         if scores[child] > scores[parent])
            return site, history, used
        flip = next(edits, None)
        if flip is None:
            path.pop()
        elif site ^ flip not in seen:
            neighbor = site ^ flip
            seen.add(neighbor)
            path.append((neighbor, flip, iter(order)))
    return None, history, ()


def reference_search(start, receipt, priority, known):
    order = list(dict.fromkeys((*priority, *FLIPS)))
    stack, visited, scores, journal = [start], {start: 0}, {}, []
    while stack:
        state = stack[-1]
        if state not in scores:
            scores[state] = known[state] if state in known else receipt(state)
            journal.append([state, scores[state], state in known])
        if scores[state] == 16:
            improvements = tuple(a ^ b for a, b in zip(stack, stack[1:]) if scores[b] > scores[a])
            return state, journal, improvements
        cursor = visited[state]
        if cursor == len(order):
            stack.pop()
            continue
        visited[state] += 1
        child = state ^ order[cursor]
        if child not in visited:
            visited[child] = 0
            stack.append(child)
    return None, journal, ()


def trajectory(base, schedule, policy, simulate, explore):
    last = None
    library = []
    record = ()
    rows = []
    for law in schedule:
        first_failure = None
        diagnostic = 0
        if last is not None:
            for index, context in enumerate(CONTEXTS):
                diagnostic += 1
                if not simulate(base, last, law, context):
                    first_failure = index + 1
                    break

        def score(site):
            return sum(simulate(base, site, law, context) for context in CONTEXTS)

        known = {last: 16} if policy != "reset" and last is not None and first_failure is None else {}
        recalled = None
        lookup = []
        final = None
        if policy == "recall":
            for site in library:
                measured = known[site] if site in known else score(site)
                lookup.append([site, measured, site in known])
                known[site] = measured
                if measured == 16:
                    final = site
                    recalled = site if site != last else None
                    break
        if final is None:
            start = last if last is not None and policy != "reset" else 0
            final, attempts, edits = explore(start, score, record if policy == "retain_history" else (), known)
        else:
            attempts, edits = [], ()
        costs = (sum(not cached for _, _, cached in lookup) + sum(not cached for _, _, cached in attempts)) * 16
        if final is not None:
            last = final
            if policy == "recall":
                library = [final, *[site for site in library if site != final]][:3]
            if policy == "retain_history" and edits:
                record = edits
        rows.append({"law": law, "first_bad_action": first_failure, "detection_actions": diagnostic,
                     "recovery_actions": costs, "mismatches_before_withdrawal": int(first_failure is not None),
                     "formed": final, "reactivated": recalled, "cached_checks": lookup, "attempts": attempts,
                     "retained_count": len(library) if policy == "recall" else int(last is not None)})
    return rows


def report_for(study, simulate, explore):
    report = protocol(study)
    source, report["joint_archive_sha256"] = source_archive()
    winner = source["profiles"]["standard"]["winners"][0]["structure"]
    base = winner // SITE_COUNT * SITE_COUNT
    report["selector_base"] = base
    report["runs"] = []
    for schedule in report["plan"]["schedules"]:
        traces = {policy: trajectory(base, schedule, policy, simulate, explore) for policy in POLICIES}
        savings = [ordinary["recovery_actions"] - history["recovery_actions"]
                   for ordinary, history in zip(traces["retain"], traces["recall"])]
        report["runs"].append({"traces": traces, "recall_actions_saved": savings})
    return report


def evidence(study="structural-recovery"):
    return report_for(study, physical, search)


def verify(report, study="structural-recovery"):
    check_replay(report, report_for(study, independent, reference_search), study)
    return sum(len(trace) for run in report["runs"] for trace in run["traces"].values())

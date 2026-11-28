"""Evidence for complete formation, all starting positions and native comparison."""

from hashlib import sha256
from pathlib import Path

from . import framework_reference as reference
from .evidence import check_replay
from .framework import CAPACITY, CONTEXTS, BodyEpisode, CandidateRing, deploy, start_offset, try_candidate
from .framework_native import native_report
from .framework_schedule import explore
from .validation import canonical_json, read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "framework.json"


def protocol():
    raw = PLAN.read_bytes()
    return read_json(raw), sha256(raw).hexdigest()


def accepted(cases):
    return {row["attempt"]: row["router"] for row in cases if row["router"] is not None}


def starts(cases):
    following = None
    results = []
    for cursor in reversed(range(2 * len(cases))):
        if cases[cursor % len(cases)]["router"] is not None:
            following = cursor
        if cursor < len(cases):
            results.append([len(cases), None] if following is None else
                           [following - cursor + 1, following % len(cases)])
    return results[::-1]


def checkpoints(plan, atlas):
    longest = max(row[0] for row in atlas)
    worst = next(index for index, row in enumerate(atlas) if row[0] == longest)
    return sorted(set(plan["fresh_seed_offsets"]) | {worst})


def archive_lines(cases):
    return [canonical_json(row) + b"\n" for row in cases]


def formation(profile, seed, *, receipts=None, raw=None, full=False, episode_factory=BodyEpisode):
    ring = CandidateRing(seed)
    digest = sha256()
    first = last = None
    context_count = 0
    rows = [] if full else None
    while ring.active():
        index = ring.next
        if receipts is None:
            row, _ = try_candidate(profile, index, episode_factory=episode_factory)
        else:
            row = receipts[index]
        digest.update(canonical_json(row) + b"\n" if raw is None else raw[index])
        context_count += row["episodes"]
        if rows is not None:
            rows.append(row)
        first = row if first is None else first
        last = row
        ring.advance(row)
    report = {
        "seed": seed, "offset": start_offset(seed), **ring.result(), "trial_digest": digest.hexdigest(),
        "physical_operations": (2 + 2 * episode_factory.samples_per_pulse) * context_count,
        "first": first, "last": last,
    }
    if rows is not None:
        report["receipts"] = rows
        report["last_episode_trace"] = try_candidate(
            profile, last["attempt"], detail=True, episode_factory=episode_factory
        )[1]
    return report


def reference_formation(seed, receipts, atlas, raw):
    offset = seed % len(receipts)
    count, final = atlas[offset]
    selected = [index % len(receipts) for index in range(offset, offset + count)]
    seen = [receipts[index] for index in selected]
    return {
        "seed": seed, "offset": offset, "attempts": count, "selected": final,
        "status": "formed" if final is not None else "exhausted",
        "trial_digest": sha256(b"".join(raw[index] for index in selected)).hexdigest(),
        "physical_operations": 4 * sum(row["episodes"] for row in seen),
        "first": seen[0], "last": seen[-1],
    }


def blocked_diagnosis():
    contexts = (0, 0, 0, 0), (1, 0, 0, 0)
    pairs = [[reference.course("blocked", socket * 4096, case)[1] for case in contexts]
             for socket in range(4)]
    for first, second in pairs:
        check_replay(first, second, "blocked observation collision")
    return {"status": "observational_alias", "contexts": [list(case) for case in contexts],
            "observation_histories_by_socket": [[item["sample"] for item in pair[0]] for pair in pairs],
            "required_actions": [0, 1]}


def build_profile(profile, plan):
    cases = [try_candidate(profile, index)[0] for index in range(CAPACITY)]
    passing = accepted(cases)
    atlas = starts(cases)
    raw = archive_lines(cases)
    first, last = plan["historical_seeds"]
    return {
        "profiles": profile, "candidate_receipts": cases, "start_atlas": atlas,
        "historical": [formation(profile, seed, receipts=cases, raw=raw) for seed in range(first, last + 1)],
        "fresh": [formation(profile, seed) for seed in checkpoints(plan, atlas)],
        "retained": [deploy(profile, index, router) for index, router in passing.items()],
        "local_schedules": [
            {"candidate": index, "context": list(context),
             **explore(profile, index, context, plan["local_exploration"])}
            for index in (list(passing) or [0]) for context in CONTEXTS
        ],
        "diagnosis": blocked_diagnosis() if profile == "blocked" else None,
    }


def summarize(plan, profiles):
    return {
        "candidates_per_profile": CAPACITY, "seed_classes": CAPACITY,
        "accepted": {profile: len(row["retained"]) for profile, row in profiles.items()},
        "formed_seed_classes": {profile: sum(pair[1] is not None for pair in row["start_atlas"])
                                for profile, row in profiles.items()},
        "max_attempts": {profile: max(pair[0] for pair in row["start_atlas"])
                         for profile, row in profiles.items()},
        "max_physical_operations": CAPACITY * plan["physical_operations_per_attempt"],
    }


def build_framework(upstream):
    plan, digest = protocol()
    profiles = {profile: build_profile(profile, plan) for profile in plan["profiles"]}
    passing = {profile: accepted(profiles[profile]["candidate_receipts"])
               for profile in plan["positive_profiles"]}
    return {
        "study": "framework", "version": plan["version"], "preregistration_sha256": digest,
        "profiles": profiles, "native": native_report(upstream, plan["native"], passing),
        "summary": summarize(plan, profiles),
    }


def verify_profile(profile, plan, evidence):
    check_replay(evidence["profiles"], profile, "profile")
    cases = [reference.evaluate(profile, index)[0] for index in range(CAPACITY)]
    check_replay(evidence["candidate_receipts"], cases, f"{profile} physical candidate census")
    passing = accepted(cases)
    check_replay(len(passing), plan["accepted_per_profile"][profile], "accepted count")
    atlas = reference.all_offsets(CAPACITY, passing)
    check_replay(evidence["start_atlas"], atlas, f"{profile} all seed offsets")
    raw = archive_lines(cases)
    first, last = plan["historical_seeds"]
    for member, seeds in (("historical", range(first, last + 1)), ("fresh", checkpoints(plan, atlas))):
        expected = [reference_formation(seed, cases, atlas, raw) for seed in seeds]
        check_replay(evidence[member], expected, f"{profile} {member} seeds")
    check_replay([row["candidate"] for row in evidence["retained"]], list(passing), "retained coverage")
    for entry in evidence["retained"]:
        reference.check_deployment(profile, entry, passing[entry["candidate"]])
    groups = [(index, list(context)) for index in (list(passing) or [0]) for context in CONTEXTS]
    check_replay([(row["candidate"], row["context"]) for row in evidence["local_schedules"]],
                 groups, "local schedule coverage")
    for (index, context), row in zip(groups, evidence["local_schedules"]):
        exact = explore(profile, index, tuple(context), plan["local_exploration"])
        check_replay({key: row[key] for key in exact}, exact, "local schedule replay")
        check_replay(exact["status"], "complete", "local scheduling completion")
        signal, _ = reference.course(profile, index, tuple(context))
        result = context[context[2]]
        check_replay([(term["signal"], term["outcomes"]) for term in exact["terminals"]],
                     [(signal, [result, 1 - result])], "unique local terminal after every schedule")
    check_replay(evidence["diagnosis"], blocked_diagnosis() if profile == "blocked" else None, "profile diagnosis")
    return passing


def check_native(plan, evidence, passing):
    check_replay(len(evidence["acquisition"]), plan["acquisition_cases"], "native acquisition coverage")
    check_replay(len(evidence["routing"]), plan["router_graph_classes"], "native routing coverage")
    for stage in ("acquisition", "routing"):
        check_replay([row["status"] for row in evidence[stage]], ["verified"] * len(evidence[stage]),
                     f"all native {stage} schedules")
    check_replay(len(evidence["physical"]), 64, "native physical control coverage")
    for row in evidence["physical"]:
        profile, context, candidate = row["profile"], row["context"], row["candidate"]
        bit, _ = reference.course(profile, candidate, context)
        router = passing[profile][candidate]
        goal = context[3]
        command = router[2 * bit + goal]
        check_replay([row["command"], row["outcome"], row["overridden_command"], row["overridden_outcome"]],
                     [command, goal, 1 - command, 1 - goal], "native physical intervention")


def verify_framework(evidence, upstream):
    plan, digest = protocol()
    check_replay(set(evidence), {"study", "version", "preregistration_sha256", "profiles", "native", "summary"},
                 "framework report fields")
    check_replay(evidence["study"], "framework", "framework study")
    check_replay(evidence["version"], plan["version"], "framework version")
    check_replay(evidence["preregistration_sha256"], digest, "framework preregistration")
    check_replay(set(evidence["profiles"]), set(plan["profiles"]), "profile matrix")
    passing = {}
    for profile in plan["profiles"]:
        row = verify_profile(profile, plan, evidence["profiles"][profile])
        if profile in plan["positive_profiles"]:
            passing[profile] = row
    summary = summarize(plan, evidence["profiles"])
    check_replay(evidence["summary"], summary, "framework summary")
    check_replay(summary["formed_seed_classes"], {"standard": CAPACITY, "repaired": CAPACITY, "blocked": 0},
                 "all positive seed classes")
    for profile in plan["positive_profiles"]:
        check_replay(summary["max_attempts"][profile], plan["expected_max_attempts"], "maximum positive attempts")
    check_native(plan["native"], evidence["native"], passing)
    check_replay(evidence["native"], native_report(upstream, plan["native"], passing), "pinned native replay")
    return summary


def trace_framework(profile, seed):
    plan, digest = protocol()
    if profile not in plan["profiles"]:
        raise ValueError("unknown framework profile")
    return {"version": plan["version"], "preregistration_sha256": digest,
            "profile": profile, **formation(profile, seed, full=True)}


def verify_trace(evidence):
    plan, digest = protocol()
    profile, seed = evidence["profile"], evidence["seed"]
    if profile not in plan["profiles"]:
        raise ValueError("unknown framework profile")
    offset = start_offset(seed)
    receipts = []
    for step in range(CAPACITY):
        index = (offset + step) % CAPACITY
        row, _ = reference.evaluate(profile, index)
        receipts.append(row)
        if row["router"] is not None:
            break
    last = receipts[-1]
    _, trace = reference.evaluate(profile, last["attempt"], detail=True)
    retained = last["attempt"] if last["router"] is not None else None
    expected = {
        "version": plan["version"], "preregistration_sha256": digest, "profile": profile, "seed": seed,
        "offset": offset, "attempts": len(receipts), "selected": retained,
        "status": "formed" if retained is not None else "exhausted",
        "trial_digest": sha256(b"".join(archive_lines(receipts))).hexdigest(),
        "physical_operations": 4 * sum(row["episodes"] for row in receipts),
        "first": receipts[0], "last": last, "receipts": receipts, "last_episode_trace": trace,
    }
    check_replay(evidence, expected, "framework formation trace")
    return expected["attempts"]

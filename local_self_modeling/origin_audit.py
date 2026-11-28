"""Checkpointed execution evidence and independent verification for the origin study."""

from collections import Counter
import gzip
from hashlib import sha256
from itertools import product

from .evidence import check_replay
from .origin_reference import BITS, WORLDS, audit, register_state, require, run_circuit
from .origin_replay import causal_cone_size, replay
from .validation import canonical_json, read_json


INTERVAL = 256


class Transcript:
    def __init__(self, settings):
        self.population = [0] * settings["population"]
        self.budget = settings["evaluations_per_seed"]
        self.evaluations = 0
        self.accepted = 0
        self.digest = sha256()
        self.checkpoints = []

    def record(self, event):
        self.evaluations += 1
        require(event["evaluation"] == self.evaluations, "nonconsecutive evaluation")
        self.digest.update(canonical_json(event))
        self.digest.update(b"\n")
        if event["accepted"]:
            self.population[event["replacement_slot"]] = self.evaluations
            self.accepted += 1
        if self.evaluations % INTERVAL == 0 or self.evaluations == self.budget:
            self.checkpoints.append({
                "evaluation": self.evaluations, "accepted": self.accepted,
                "population_births": self.population.copy(), "sha256": self.digest.hexdigest(),
            })

    def report(self):
        require(self.evaluations == self.budget, "incomplete transcript")
        return {"evaluations": self.evaluations, "accepted": self.accepted,
                "checkpoints": self.checkpoints}


def normalize(value):
    return read_json(canonical_json(value))


def inputs(path):
    from .origin import PLAN

    archive = path.read_bytes()
    preregistration = PLAN.read_bytes()
    source = read_json(gzip.decompress(archive))
    plan = read_json(preregistration)
    binding = {"archive_sha256": sha256(archive).hexdigest(),
               "preregistration_sha256": sha256(preregistration).hexdigest()}
    check_replay(source["version"], plan["version"], "source origin version")
    check_replay(source["study"], "origin", "source origin study")
    check_replay(source["preregistration"], binding["preregistration_sha256"], "origin preregistration")
    return source, plan, binding


def intervention_rows(genome, fixed_pulses=None):
    cases = []
    for body, actuator, target in product(WORLDS, BITS, BITS):
        pulses = body if fixed_pulses is None else fixed_pulses
        signals = run_circuit(genome, pulses, actuator, target)
        effect = body[actuator]
        cases.append({
            "body": list(body), "actuator": actuator, "target": target, "pulses": list(pulses),
            "memory": list(register_state(genome[0], pulses)), "signals": signals,
            "effect": effect, "action": signals[-1], "outcome": effect ^ signals[-1],
            "overrides": [
                {"gate": gate, "forced": 1 - value, "action": action, "outcome": effect ^ action}
                for gate, value in enumerate(signals[:-1])
                for action in (run_circuit(genome, pulses, actuator, target, override=gate)[-1],)
            ],
        })
    gates = []
    for gate in range(len(genome[1]) - 1):
        polarities = {row["effect"] ^ row["signals"][gate] for row in cases}
        changes = sum(row["action"] != row["overrides"][gate]["action"] for row in cases)
        gates.append({
            "gate": gate, "effect_polarity": next(iter(polarities)) if len(polarities) == 1 else None,
            "action_changes": changes, "causal_predictor": len(polarities) == 1 and changes == len(cases),
        })
    return {"genome": genome, "cases": cases, "gates": gates,
            "physical_reward": sum(row["target"] == row["outcome"] for row in cases)}


def controls(source):
    positive = source["witnesses"]["factorized"]["genome"]
    shortcut = source["witnesses"]["compact_direct"]["genome"]
    registers, direct = shortcut
    unused = (registers, (positive[1][0], direct[0], ((1, 2, 5), direct[2][1])))
    rows = normalize({
        "causal_predictor": intervention_rows(positive),
        "unused_predictor": intervention_rows(unused),
        "goal_dependent_signal": intervention_rows(shortcut),
        "stale_sensor": intervention_rows(positive, fixed_pulses=(1, 0)),
    })
    yes = rows["causal_predictor"]
    unused = rows["unused_predictor"]
    direct = rows["goal_dependent_signal"]
    stale = rows["stale_sensor"]
    require(yes["physical_reward"] == 16 and yes["gates"][0]["causal_predictor"],
            "the positive control did not use the predictor")
    require(unused["physical_reward"] == 16 and unused["gates"][0]["effect_polarity"] == 0
            and unused["gates"][0]["action_changes"] == 0
            and not any(gate["causal_predictor"] for gate in unused["gates"]),
            "the disconnected predictor control did not isolate observational agreement")
    require(direct["physical_reward"] == 16 and direct["gates"][0]["action_changes"] == 16
            and direct["gates"][0]["effect_polarity"] is None
            and not any(gate["causal_predictor"] for gate in direct["gates"]),
            "the goal-dependent control did not isolate causal influence")
    require(stale["physical_reward"] == 8
            and not any(gate["causal_predictor"] for gate in stale["gates"]),
            "stale pulses carried information about the current body")
    return rows


def summary(rows):
    return {"runs": len(rows), "evaluations": sum(row["evaluations"] for row in rows),
            "accepted": sum(row["accepted"] for row in rows),
            "checkpoints": sum(len(row["checkpoints"]) for row in rows)}


def check_source_claims(source, plan):
    require(set(source["witnesses"]) == {"factorized", "direct", "compact_direct"},
            "origin witness set is incomplete or unexpected")
    audit(source, plan)
    for witness in source["witnesses"].values():
        circuit = tuple((tuple(wires), mask) for wires, mask in witness["genome"][1])
        check_replay(witness["reward"], 16, "origin witness physical reward")
        check_replay(witness["live_gates"], causal_cone_size(circuit), "origin witness gate count")
    aggregate = {}
    for arm in plan["selection"]["arms"]:
        rows = [row for row in source["runs"] if row["arm"] == arm]
        aggregate[arm] = {
            "runs": len(rows),
            "perfect_reached": len([row for row in rows if row["best"]["reward"] == 16]),
            "predictor_reached": len([row for row in rows if row["first_predictor_lineage"]]),
            "final_predictor": len([row for row in rows
                                    if row["final"]["reward"] == 16 and row["final"]["predictive_gates"]]),
            "perfect_without_predictor_reached": len([
                row for row in rows if row["perfect_variants"] - row["predictive_perfect_variants"] > 0
            ]),
            "best_score_histogram": dict(Counter(str(row["best"]["reward"]) for row in rows)),
        }
    check_replay(source["summary"], aggregate, "origin published frequency summary")


def audit_runs(source, plan, *, expected=None):
    settings = plan["selection"]
    matrix = [(arm, seed) for arm in settings["arms"] for seed in range(settings["seeds"])]
    check_replay([(row["arm"], row["seed"]) for row in source["runs"]], matrix, "origin run matrix")
    if expected is not None:
        check_replay([(row["arm"], row["seed"]) for row in expected], matrix, "audit run matrix")
        run = replay
    else:
        from .origin import evolution

        run = evolution
    rows = []
    for index, original in enumerate(source["runs"]):
        arm, seed = matrix[index]
        transcript = Transcript(settings)
        result = run(settings, arm, seed, observer=transcript.record)
        location = f"{arm}/{seed}"
        check_replay(original, normalize(result), f"{location} origin outcome")
        row = {"arm": arm, "seed": seed, **transcript.report()}
        if expected is not None:
            check_replay(expected[index], row, f"{location} transcript")
        rows.append(row)
    return rows


def build_origin_audit(path):
    source, plan, binding = inputs(path)
    rows = audit_runs(source, plan)
    return {"version": 1, "study": "origin-audit", "source": binding, "interval": INTERVAL,
            "runs": rows, "summary": summary(rows), "controls": controls(source)}


def verify_origin_audit(report, path):
    source, plan, binding = inputs(path)
    require(set(report) == {"version", "study", "source", "interval", "runs", "summary", "controls"},
            "missing or unexpected origin audit fields")
    check_replay(report["version"], 1, "origin audit version")
    check_replay(report["study"], "origin-audit", "origin audit study")
    check_replay(report["interval"], INTERVAL, "checkpoint interval")
    check_replay(report["source"], binding, "origin source binding")
    check_replay(report["controls"], controls(source), "causal control panels")
    check_source_claims(source, plan)
    rows = audit_runs(source, plan, expected=report["runs"])
    total = summary(rows)
    check_replay(report["summary"], total, "origin audit summary")
    return total["evaluations"]


def archived_run(source, settings, arm, seed):
    require(type(arm) is str and arm in settings["arms"], "unknown origin experiment arm")
    require(type(seed) is int and 0 <= seed < settings["seeds"], "seed is outside the declared matrix")
    index = settings["arms"].index(arm) * settings["seeds"] + seed
    row = source["runs"][index]
    check_replay((row["arm"], row["seed"]), (arm, seed), "trace origin identity")
    return row


def build_origin_trace(path, arm, seed):
    from .origin import evolution

    source, plan, binding = inputs(path)
    settings = plan["selection"]
    original = archived_run(source, settings, arm, seed)
    transcript = Transcript(settings)
    events = []

    def record(event):
        transcript.record(event)
        events.append(event)

    result = normalize(evolution(settings, arm, seed, observer=record))
    check_replay(original, result, "archived origin outcome")
    return {"version": 1, "study": "origin-trace", "source": binding, "arm": arm, "seed": seed,
            "transcript": transcript.report(), "events": events, "outcome": result}


def verify_origin_trace(report, path):
    source, plan, binding = inputs(path)
    require(set(report) == {"version", "study", "source", "arm", "seed", "transcript", "events", "outcome"},
            "missing or unexpected origin trace fields")
    check_replay(report["version"], 1, "origin trace version")
    check_replay(report["study"], "origin-trace", "origin trace study")
    check_replay(report["source"], binding, "origin source binding")
    settings = plan["selection"]
    arm, seed = report["arm"], report["seed"]
    original = archived_run(source, settings, arm, seed)
    events = report["events"]
    require(type(events) is list and len(events) == settings["evaluations_per_seed"],
            "incomplete or extra evaluation events")
    transcript = Transcript(settings)

    def record(event):
        index = event["evaluation"] - 1
        check_replay(events[index], normalize(event), f"{arm}/{seed} evaluation {index + 1}")
        transcript.record(event)

    result = normalize(replay(settings, arm, seed, observer=record))
    check_replay(report["outcome"], result, "origin trace outcome")
    check_replay(original, result, "archived origin outcome")
    check_replay(report["transcript"], transcript.report(), "origin trace checkpoints")
    return len(events)

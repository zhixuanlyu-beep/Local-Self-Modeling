"""Held-out seed replication and exact counterfactual interface checks."""

from hashlib import sha256
from pathlib import Path

from .evidence import check_replay
from .interface_checks import census, check_witness, reference_census, witness
from .origin import evolution, summary
from .origin_audit import Transcript, check_source_claims, inputs, normalize
from .origin_reference import require
from .origin_replay import replay
from .validation import read_json


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "origin-extension.json"


def declared(path):
    source, origin_plan, binding = inputs(path)
    specification = PLAN.read_bytes()
    plan = read_json(specification)
    check_replay(plan["origin_plan_sha256"], binding["preregistration_sha256"], "frozen origin protocol")
    block = plan["replication"]
    require(block["seed_count"] > 0 and block["first_seed"] >= origin_plan["selection"]["seeds"],
            "replication seeds overlap the original block")
    return source, origin_plan, plan, {**binding, "extension_sha256": sha256(specification).hexdigest()}


def replicates(settings, block, *, expected=None):
    matrix = [
        (arm, seed) for arm in settings["arms"]
        for seed in range(block["first_seed"], block["first_seed"] + block["seed_count"])
    ]
    if expected is not None:
        check_replay([(row["outcome"]["arm"], row["outcome"]["seed"]) for row in expected],
                     matrix, "replication matrix")
    run = evolution if expected is None else replay
    rows = []
    for index, (arm, seed) in enumerate(matrix):
        transcript = Transcript(settings)
        outcome = normalize(run(settings, arm, seed, observer=transcript.record))
        row = {"outcome": outcome, "transcript": transcript.report()}
        if expected is not None:
            check_replay(expected[index], row, f"replication {arm}/{seed}")
        rows.append(row)
    return rows


def block_summary(rows, source):
    replication = summary([row["outcome"] for row in rows])
    return {
        "original": source["summary"], "replication": replication,
        "evaluations": sum(row["transcript"]["evaluations"] for row in rows),
        "checkpoints": sum(len(row["transcript"]["checkpoints"]) for row in rows),
    }


def build_extension(path):
    source, origin_plan, plan, binding = declared(path)
    rows = replicates(origin_plan["selection"], plan["replication"])
    table = [{"name": item["name"], "counts": census(item), "witness": witness(item)}
             for item in plan["interfaces"]]
    return {"version": 1, "study": "origin-extension", "source": binding, "interfaces": table,
            "runs": rows, "summary": block_summary(rows, source)}


def verify_extension(report, path):
    source, origin_plan, plan, binding = declared(path)
    require(set(report) == {"version", "study", "source", "interfaces", "runs", "summary"},
            "missing or unexpected origin extension fields")
    check_replay(report["version"], 1, "origin extension version")
    check_replay(report["study"], "origin-extension", "origin extension study")
    check_replay(report["source"], binding, "origin extension source binding")
    check_source_claims(source, origin_plan)
    check_replay([row["name"] for row in report["interfaces"]],
                 [case["name"] for case in plan["interfaces"]], "interface matrix")
    for item, row in zip(plan["interfaces"], report["interfaces"]):
        check_replay(set(row), {"name", "counts", "witness"}, "interface fields")
        check_replay(row["counts"], reference_census(item), f"{item['name']} independent counts")
        check_witness(item, row["witness"])
    rows = replicates(origin_plan["selection"], plan["replication"], expected=report["runs"])
    total = block_summary(rows, source)
    check_replay(report["summary"], total, "extension summary")
    return total["evaluations"]

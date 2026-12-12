"""Retrospective decoder audit of the archived three-tank holdout."""

from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

from .evidence import check_replay
from .validation import read_json, read_validation

ROOT = Path(__file__).resolve().parents[1]
CODES = ("00", "01", "10", "11")


def inputs():
    raw = (ROOT / "experiments/physical-evidence-audit.json").read_bytes()
    audit = read_json(raw)
    plan = (ROOT / "experiments/hardware-leak-localization.json").read_bytes()
    calibration = (ROOT / "results/hardware-leak-calibration.json").read_bytes()
    predictions = (ROOT / "results/hardware-leak-predictions.json").read_bytes()
    report = read_validation(ROOT / "results/hardware-leak-localization.json.gz")
    frozen = read_json(predictions)
    check_replay(sha256(plan).hexdigest(), audit["plan_sha256"], "original protocol")
    check_replay(read_json(calibration)["plan_sha256"], audit["plan_sha256"], "calibration")
    check_replay(sha256(calibration).hexdigest(), frozen["calibration_sha256"], "model")
    check_replay(sha256(predictions).hexdigest(), audit["predictions_sha256"], "flags")
    check_replay(report["predictions_sha256"], audit["predictions_sha256"], "scoring")
    check_replay(sorted(frozen["flags"]), sorted(audit["methods"]), "interfaces")
    check_replay(len(frozen["seconds"]), report["scored_seconds"], "coverage")
    return sha256(raw).hexdigest(), frozen, report


def summarize(seconds, codes, labels, local):
    groups = {code: {} for code in CODES}
    paired = Counter()
    for t, code, label, reference in zip(seconds, codes, labels, local, strict=True):
        groups[code].setdefault(label, []).append(t)
        paired[f"{int(reference == label)}{int(code == label)}"] += 1
    # For each code, a decoder can choose exactly one label, even in hindsight.
    ceiling = sum(max(map(len, cases.values()), default=0) for cases in groups.values())
    conflicts = {code: {label: times[0] for label, times in cases.items()}
                 for code, cases in groups.items() if len(cases) > 1}
    counts = {code: {label: len(times) for label, times in cases.items()}
              for code, cases in groups.items() if cases}
    return {"counts": counts, "correct": paired["01"] + paired["11"], "ceiling": ceiling,
            "paired": {key: paired[key] for key in CODES}, "conflicts": conflicts}


def evidence():
    digest, frozen, report = inputs()
    seconds = frozen["seconds"]
    labels = ["".join(str(int(t >= onset)) for onset in report["meter_onsets"]) for t in seconds]
    streams = {name: [f"{a}{b}" for a, b in rows] for name, rows in frozen["flags"].items()}
    methods = {name: summarize(seconds, codes, labels, streams["local"])
               for name, codes in streams.items()}
    return {"study": "physical-evidence-audit", "audit_sha256": digest,
            "meter_onsets": report["meter_onsets"], "methods": methods,
            "local_beats_global_ceiling": methods["local"]["correct"] > methods["global_residual"]["ceiling"]}


def verify(data):
    """Enumerate every decoder rather than relying on the majority formula."""
    digest, frozen, report = inputs()
    first, second = report["meter_onsets"]
    times = frozen["seconds"]
    truth = [2 * (t >= first) + (t >= second) for t in times]
    streams = {k: [2 * x + y for x, y in pairs] for k, pairs in frozen["flags"].items()}
    methods = {}
    for method, codes in streams.items():
        rows = list(zip(codes, truth, strict=True))
        scores = [sum(table[x] == y for x, y in rows) for table in product(range(4), repeat=4)]
        correct = sum(x == y for x, y in rows)
        check_replay(round(correct / len(times), 10), report["metrics"][method]["exact_mask_accuracy"], method)
        paired = [0] * 4
        witnesses = {}
        for i, (x, y) in enumerate(rows):
            paired[2 * (streams["local"][i] == y) + (x == y)] += 1
            witnesses.setdefault(CODES[x], {}).setdefault(CODES[y], times[i])
        counts = {CODES[x]: dict(Counter(CODES[y] for c, y in rows if c == x))
                  for x in set(codes)}
        methods[method] = {"counts": counts, "correct": correct, "ceiling": max(scores),
                           "paired": dict(zip(CODES, paired)),
                           "conflicts": {k: v for k, v in witnesses.items() if len(v) >= 2}}
    check_replay(data, {"study": "physical-evidence-audit", "audit_sha256": digest,
                        "meter_onsets": [first, second], "methods": methods,
                        "local_beats_global_ceiling": methods["global_residual"]["ceiling"] < methods["local"]["correct"]},
                 "physical decoder audit")
    return len(methods) * 256

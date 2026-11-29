"""Prospective physical four-tank validation with explicit common support."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist

from .evidence import check_replay
from .validation import canonical_json, read_json, read_validation, write_validation


PLAN = Path(__file__).resolve().parents[1] / "experiments" / "hardware-intaset.json"
COLUMNS = ("Tank 1", "Tank 2", "Tank 3", "Tank 4", "Pump 1", "Pump 2")


@dataclass(frozen=True)
class Windows:
    levels: np.ndarray
    commands: np.ndarray
    change: np.ndarray
    start: np.ndarray

    def take(self, rows):
        return Windows(self.levels[rows], self.commands[rows], self.change[rows], self.start[rows])

    def groups(self, digits):
        groups = defaultdict(list)
        for index, command in enumerate(np.round(self.commands, digits)):
            groups[tuple(command)].append(index)
        return groups


def read_windows(archive, mode, split, plan):
    suffix = f"InTaSet-ID-{mode}_{split}.xlsx"
    matches = [name for name in archive.namelist() if name.endswith("/" + suffix)]
    if len(matches) != 1:
        raise ValueError(f"expected one workbook for {mode} {split}")
    workbook = load_workbook(BytesIO(archive.read(matches[0])), read_only=True, data_only=True)
    try:
        rows = workbook.active.iter_rows(max_col=1 + len(COLUMNS), values_only=True)
        header = next(rows)
        columns = tuple(value.strip(" -") for value in header[1:])
        check_replay(columns, COLUMNS, f"{mode} {split} input and output columns")
        data = np.asarray(list(rows), dtype=float)
    finally:
        workbook.close()
    ticks = plan["ticks_per_window"]
    retained = []
    dropped = defaultdict(int)
    for start in range(0, len(data) - ticks, ticks):
        section = data[start:start + ticks + 1]
        if not np.isfinite(section).all():
            dropped["nonfinite"] += 1
        elif np.max(np.abs(np.diff(section[:, 0]) - plan["sample_interval_seconds"])) > plan["time_tolerance_seconds"]:
            dropped["irregular_time"] += 1
        elif np.max(np.abs(section[:-1, 5:] - section[0, 5:])) > plan["command_change_tolerance"]:
            dropped["command_changes"] += 1
        else:
            retained.append(start)
    indices = np.asarray(retained, dtype=int)
    first, last = data[indices], data[indices + ticks]
    windows = Windows(first[:, 1:5], first[:, 5:], last[:, 1:5] - first[:, 1:5], indices)
    return windows, {"source_rows": len(data), "usable_windows": len(indices), "dropped": dict(dropped)}


def read_split(archive, split, plan):
    result = [read_windows(archive, mode, split, plan) for mode in plan["modes"]]
    return tuple(pair[0] for pair in result), {mode: pair[1] for mode, pair in zip(plan["modes"], result)}


def context_features(windows):
    levels = windows.levels
    commands = windows.commands / 100
    interactions = (levels[:, :, None] * commands[:, None, :]).reshape(len(levels), 8)
    return np.column_stack((levels, np.sqrt(np.maximum(0, levels)), commands, interactions))


def pump_features(windows):
    pumps = windows.commands / 100
    return np.column_stack((pumps, pumps ** 2, pumps[:, 0] * pumps[:, 1]))


def scales(values):
    spread = np.std(values, axis=0)
    return np.where(spread > 1e-10, spread, 1)


def standardization(values):
    return {"center": np.mean(values, axis=0).tolist(), "scale": scales(values).tolist()}


def design_matrix(values, normalization):
    transformed = (values - normalization["center"]) / normalization["scale"]
    return np.column_stack((np.ones(len(values)), transformed))


def ridge(x, y, penalty, weights=None):
    left = x.T if weights is None else x.T * weights
    regularizer = np.eye(x.shape[1]) * penalty * len(x)
    regularizer[0, 0] = 0
    return np.linalg.solve(left @ x + regularizer, left @ y)


def balanced_classifier(designs, penalty):
    lengths = tuple(map(len, designs))
    labels = np.repeat((0, 1), lengths)
    weights = np.concatenate([np.full(length, sum(lengths) / (2 * length)) for length in lengths])
    return ridge(np.concatenate(designs), labels, penalty, weights).tolist()


def fit_models(configurations, plan):
    if any(len(w.levels) < 10 for w in configurations):
        raise ValueError("too few training windows for the registered fit")
    penalty = plan["ridge_penalty_per_row"]
    context = tuple(map(context_features, configurations))
    pump = tuple(map(pump_features, configurations))
    context_scale = standardization(np.concatenate(context))
    pump_scale = standardization(np.concatenate(pump))
    context_design = tuple(design_matrix(x, context_scale) for x in context)
    pump_design = tuple(design_matrix(x, pump_scale) for x in pump)
    response = tuple(w.change for w in configurations)
    by_mode = tuple(ridge(x, y, penalty) for x, y in zip(context_design, response))
    joint = ridge(np.concatenate(context_design), np.concatenate(response), penalty)
    residuals = np.concatenate([y - x @ v for x, y, v in zip(context_design, response, by_mode)])
    return {"mode_models": [m.tolist() for m in by_mode], "pooled_model": joint.tolist(),
            "context_scale": context_scale, "pump_scale": pump_scale,
            "pump_classifier": balanced_classifier(pump_design, penalty),
            "context_classifier": balanced_classifier(context_design, penalty),
            "state_scale": scales(np.concatenate([w.levels for w in configurations])).tolist(),
            "residual_scale": scales(residuals).tolist()}


def shared_indices(left, right, scales, tolerance):
    distances = cdist(left / scales, right / scales)
    if tolerance is None:
        rows, columns = linear_sum_assignment(distances)
    else:
        graph = csr_matrix(distances <= tolerance)
        matches = maximum_bipartite_matching(graph, perm_type="column")
        rows = np.flatnonzero(matches >= 0)
        columns = matches[rows]
    return sorted((float(distances[i, j]), int(i), int(j)) for i, j in zip(rows, columns))


def supported_indices(configurations, training, command, candidates, scale, tolerance, grouped_train):
    kept = []
    for mode, rows in enumerate(candidates):
        points = configurations[mode].levels[rows] / scale
        supported = np.ones(len(rows), dtype=bool)
        for source, groups in zip(training, grouped_train):
            baseline = groups.get(command, [])
            if not baseline:
                supported[:] = False
                break
            distances = cdist(points, source.levels[baseline] / scale)
            supported &= distances.min(axis=1) <= tolerance
        kept.append(rows[supported])
    return kept


def cohort(configurations, training, model, plan, strict):
    digits = plan["command_digits"]
    scale = np.asarray(model["state_scale"])
    groups = [w.groups(digits) for w in configurations]
    train_groups = [w.groups(digits) for w in training]
    tolerance = plan["paired_state_distance"] if strict else None
    pairs = []
    pair_counts = []
    for command in sorted(groups[0].keys() & groups[1].keys()):
        left, right = [np.asarray(g[command]) for g in groups]
        if strict:
            left, right = supported_indices(configurations, training, command, (left, right), scale, tolerance, train_groups)
        if not len(left) or not len(right):
            continue
        matches = shared_indices(configurations[0].levels[left], configurations[1].levels[right], scale, tolerance)
        admitted = matches[:plan["max_pairs_per_command"]]
        if admitted:
            pairs.extend((distance, left[i], right[j]) for distance, i, j in admitted)
            pair_counts.append({"command": command, "admitted": len(admitted), "maximum_before_cap": len(matches)})
    left = np.asarray([i for _, i, _ in pairs], dtype=int)
    right = np.asarray([j for _, _, j in pairs], dtype=int)
    summaries = {"pairs": len(pairs), "commands": len(pair_counts), "by_command": pair_counts,
                 "distance_range": [min(p[0] for p in pairs), max(p[0] for p in pairs)] if pairs else None,
                 "paired_window_starts": [configurations[0].start[left].tolist(), configurations[1].start[right].tolist()]}
    return (configurations[0].take(left), configurations[1].take(right)), summaries


def score(configurations, model):
    if any(not len(w.levels) for w in configurations):
        return None
    rmse = []
    classifications = defaultdict(list)
    scale = model["residual_scale"]
    for label, windows in enumerate(configurations):
        design = design_matrix(context_features(windows), model["context_scale"])
        pump = design_matrix(pump_features(windows), model["pump_scale"])
        predictions = [design @ m for m in model["mode_models"]]
        pooled = design @ model["pooled_model"]

        def distances(change):
            return np.asarray([np.mean(((estimate - change) / scale) ** 2, axis=1) for estimate in predictions])

        losses = distances(windows.change)
        ours = float(np.sqrt(np.mean(losses[label])))
        shared = float(np.sqrt(np.mean(((pooled - windows.change) / scale) ** 2)))
        rmse.append({"correct_model": ours, "pooled_model": shared, "relative_reduction": 1 - ours / shared if shared else 0})
        predictions = {"real_response": np.argmin(losses, axis=0),
                       "erased_response": np.argmin(distances(pooled), axis=0),
                       "pre_probe_context": design @ model["context_classifier"] >= 0.5,
                       "pumps_only": pump @ model["pump_classifier"] >= 0.5}
        for key, decision in predictions.items():
            classifications[key].append(float(np.mean(decision == label)))
    return {"windows": [len(w.levels) for w in configurations], "rmse": rmse,
            "classification": {key: {"recall_by_mode": recall, "balanced_accuracy": sum(recall) / 2}
                               for key, recall in classifications.items()}}


def evaluate(configurations, training, model, plan):
    command_only, command_support = cohort(configurations, training, model, plan, strict=False)
    primary, overlap = cohort(configurations, training, model, plan, strict=True)
    primary_metrics = score(primary, model)
    sufficient = overlap["pairs"] >= plan["minimum_pairs"] and overlap["commands"] >= plan["minimum_commands"]
    checks = None
    if sufficient:
        classifiers = primary_metrics["classification"]
        real = classifiers["real_response"]["balanced_accuracy"]
        best_control = max(row["balanced_accuracy"] for key, row in classifiers.items() if key != "real_response")
        checks = {"per_configuration_prediction": all(row["relative_reduction"] >= plan["required_rmse_reduction"]
                                                       for row in primary_metrics["rmse"]),
                  "response_diagnosis": real >= plan["required_balanced_accuracy"],
                  "response_improves_on_controls": real - best_control >= plan["required_accuracy_gain_over_controls"]}
    verdict = "inconclusive_support" if checks is None else ("passed" if all(checks.values()) else "failed_prediction")
    return {"verdict": verdict, "primary_checks": checks, "primary_support": overlap, "primary": primary_metrics,
            "descriptive_full": score(configurations, model), "command_only_support": command_support,
            "descriptive_command_only": score(command_only, model)}


def state_overlap_ceiling(configurations, model, plan):
    """Diagnose whether the holdout itself or the training constraint limits overlap."""
    groups = [w.groups(plan["command_digits"]) for w in configurations]
    scale = np.asarray(model["state_scale"])
    nearest = None
    matches = 0
    for command in sorted(groups[0].keys() & groups[1].keys()):
        left, right = [w.levels[g[command]] for w, g in zip(configurations, groups)]
        gap = float(np.min(cdist(left / scale, right / scale)))
        nearest = gap if nearest is None else min(nearest, gap)
        matches += len(shared_indices(left, right, scale, plan["paired_state_distance"]))
    return {"nearest_same_command_distance": nearest, "maximum_pairs_without_training_constraint": matches}


def stable_precision(value):
    if isinstance(value, dict):
        return {key: stable_precision(entry) for key, entry in value.items()}
    if isinstance(value, (list, tuple)):
        return [stable_precision(entry) for entry in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 9)
    return value


def calibrate(archive, plan, plan_sha):
    training, source = read_split(archive, "Training", plan)
    index = [int(len(w.levels) * plan["train_forecast_fraction"]) for w in training]
    prefix = tuple(w.take(slice(0, i)) for w, i in zip(training, index))
    validation_blocks = tuple(w.take(slice(i, None)) for w, i in zip(training, index))
    internal = stable_precision(fit_models(prefix, plan))
    return training, stable_precision({"study": "hardware-intaset-forecast", "plan_sha256": plan_sha,
                                       "training_sources": source, "model": fit_models(training, plan),
                                       "blocked_training_forecasts": evaluate(validation_blocks, prefix, internal, plan)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "validate", "verify"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--forecast", type=Path, default=Path("results/hardware-intaset-forecast.json"))
    parser.add_argument("--report", type=Path, default=Path("results/hardware-intaset.json.gz"))
    args = parser.parse_args()
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    check_replay(sha256(args.dataset.read_bytes()).hexdigest(), plan["dataset"]["sha256"], "pinned physical archive")
    with ZipFile(args.dataset) as archive:
        training, expected = calibrate(archive, plan, sha256(raw).hexdigest())
        if args.stage == "calibrate":
            args.forecast.write_bytes(canonical_json(expected) + b"\n")
            return
        raw_forecast = args.forecast.read_bytes()
        frozen = read_json(raw_forecast)
        check_replay(frozen, expected, "the training-only forecast is exactly reproducible")
        heldout, source = read_split(archive, "Testing", plan)
    report = stable_precision({"study": "hardware-intaset", "forecast_sha256": sha256(raw_forecast).hexdigest(),
                               "heldout_sources": source, **evaluate(heldout, training, frozen["model"], plan),
                               "exploratory_overlap_ceiling": state_overlap_ceiling(heldout, frozen["model"], plan)})
    if args.stage == "verify":
        check_replay(read_validation(args.report), report, "physical four-tank held-out replay")
    else:
        write_validation(args.report, report)
    print(f"physical validation: {report['verdict']}")


if __name__ == "__main__":
    main()

"""Replay the frozen DFKI V1 policy-level terminal endpoint from local raw CSVs."""
import argparse
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import cos, isfinite
from pathlib import Path

GROUPS = ("ilqr_tvlqr_lqr", "sac_lqr", "MC-PILCO")
MATCHES = ((2, 3, 6, 7, 8, 9), (5, 8, 9), (3, 5, 7))
STATE = ("pos_meas1", "pos_meas2", "vel_meas1", "vel_meas2")


def trace(path):
    with path.open(newline="") as fp:
        rows = [(float(r["time"]), *(float(r[c]) for c in STATE))
                for r in csv.DictReader(fp)]
    t = [row[0] for row in rows]
    if not (t[0] == 0 and 0 < t[-1] <= 10.05
            and all(all(map(isfinite, row)) for row in rows)
            and all(a < b for a, b in zip(t, t[1:]))):
        raise ValueError(f"Invalid trace: {path}")
    heights = [-0.2*cos(a)-0.3*cos(a+b) for _, a, b, _, _ in rows]
    stable = [x > 0.45 for s, x in zip(t, heights) if s >= 9]
    with path.with_name("scores.csv").open(newline="") as scores:
        labels = list(csv.DictReader(scores))
    if len(labels) != 1 or float(labels[0]["Swingup Success"]) not in (0, 1):
        raise ValueError(f"Invalid official label: {path}")
    observed = t[-1] >= 9.95
    return {"start": rows[0][1:], "end_time": t[-1], "last_logged_height": heights[-1],
            "official": bool(float(labels[0]["Swingup Success"])),
            "terminal": heights[-1] > 0.45 if observed else None,
            "last_second": all(stable) if observed else None,
            "sha256": sha256(path.read_bytes()).hexdigest()}


def replay(root):
    runs = [[trace(root / g / f"experiment{i:02d}" / "trajectory.csv")
             for i in range(1, 11)] for g in GROUPS]
    if len({x["sha256"] for panel in runs for x in panel}) != 30:
        raise ValueError("Duplicate trace")
    anchor = runs[0][MATCHES[0][0] - 1]["start"]
    exact = []
    for panel, ids in zip(runs, MATCHES):
        matching = tuple(i for i, x in enumerate(panel, 1) if x["start"] == anchor)
        if matching != ids:
            raise ValueError(f"Recorded starts disagree: {matching} vs {ids}")
        exact.append([panel[i - 1] for i in ids])
    selected = [0, 0, 0]
    won = 0
    selected_missing = selected_geometric_passes = 0
    for fold in product(*(range(len(panel)) for panel in exact)):
        rates = [Fraction(sum(r["official"] for j, r in enumerate(panel) if j != k),
                          len(panel) - 1)
                 for panel, k in zip(exact, fold)]
        rank = max(range(len(GROUPS)), key=rates.__getitem__)
        selected[rank] += 1
        checked = exact[rank][fold[rank]]
        won += checked["official"]
        selected_missing += checked["terminal"] is None
        selected_geometric_passes += checked["terminal"] is True
    group_rates = [Fraction(sum(r["official"] for r in p), len(p)) for p in exact]
    counts = lambda pp, flag: [sum(r[flag] is True for r in p) for p in pp]
    missing = lambda pp: [sum(r["terminal"] is None for r in p) for p in pp]
    return {"controllers": GROUPS, "matched_ids": MATCHES, "matched_start": anchor,
            "table": {"all_official": counts(runs, "official"),
                      "all_missing": missing(runs),
                      "all_terminal": counts(runs, "terminal"),
                      "all_last_second": counts(runs, "last_second"),
                      "exact_official": counts(exact, "official"),
                      "exact_missing": missing(exact),
                      "exact_terminal": counts(exact, "terminal"),
                      "exact_last_second": counts(exact, "last_second")},
            "favorite_training_only": {"selected_folds": selected, "passes": won,
                                       "folds": sum(selected), "geometry_passes": selected_geometric_passes,
                                       "geometry_missing": selected_missing},
            "uniform_controller_success": str(sum(group_rates) / 3),
            "trials_in_index_order": dict(zip(GROUPS, runs))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_root", type=Path)
    print(json.dumps(replay(parser.parse_args().csv_root), indent=2, allow_nan=False))

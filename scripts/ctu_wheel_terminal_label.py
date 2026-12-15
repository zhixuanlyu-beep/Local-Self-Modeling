"""Frozen day-to-day outcome prediction on the public CTU wheel recordings."""
import argparse
import csv
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import random
from collections import Counter
from statistics import mean, pstdev

MD5 = "4d3fc96dd31f8e15c8ceaac6e6f0e838"
CHANNELS = ("force_x", "force_y", "force_z", "torque_x", "torque_y", "torque_z")


def read_trials(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != MD5:
            raise ValueError("archive MD5 mismatch")
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    support, lengths, trials, seen = {}, {}, {5: [], 6: []}, set()
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = csv.DictReader(f)
        rows.fieldnames = [name.strip().lower() for name in rows.fieldnames or ()]
        if not {"idx", "label", "meas_id", *CHANNELS} <= set(rows.fieldnames or ()):
            raise ValueError(f"unexpected field names: {rows.fieldnames}")
        for idx, group in groupby(rows, lambda r: int(r["idx"])):
            if idx in seen:
                raise ValueError(f"discontiguous recording {idx}")
            seen.add(idx)
            meta = set()
            records = []
            for row in group:
                meta.add((int(row["meas_id"]), row["label"].lower()))
                signals = tuple(float(row[k]) for k in CHANNELS)
                if not all(map(math.isfinite, signals)):
                    raise ValueError(f"nonfinite signal for {idx}")
                records.append(signals)
            if len(meta) != 1:
                raise ValueError(f"day or label changed within recording {idx}")
            day, label = meta.pop()
            if day not in range(1, 7) or label not in ("true", "false"):
                raise ValueError(f"invalid metadata for {idx}: {day}, {label}")
            support.setdefault(day, Counter())[label] += 1
            lengths.setdefault(day, []).append(len(records))
            if day in trials:
                trials[day].append((label == "true", records))
    if seen != set(range(1, 525)):
        raise ValueError("recording identifiers do not match published 1–524")
    description = {"archive_md5": MD5, "archive_sha256": sha, "recordings": len(seen),
                   "day_support": support,
                   "day_recording_length_range": {d: [min(s), max(s)] for d, s in lengths.items()}}
    return description, trials


def summarize(seq):
    n = len(seq)
    if n < 4:
        raise ValueError("four blocks require at least four samples")
    return tuple(stat for signal in zip(*seq)
                 for stat in (mean(signal), pstdev(signal),
                              *(mean(signal[k*n//4:(k+1)*n//4]) for k in range(4))))


def predict_centroid(train, test):
    all_columns = tuple(zip(*(x for _, x in train)))
    scale = tuple(pstdev(c) for c in all_columns)
    centers = {label: tuple(mean(c) for c in zip(*(x for y, x in train if y == label)))
               for label in (False, True)}
    if not any(scale):
        return [None] * len(test)
    result = []
    for _, x in test:
        distance = {l: sum(((v - c)/s)**2 for v, c, s in zip(x, center, scale) if s)
                    for l, center in centers.items()}
        result.append(None if distance[False] == distance[True] else distance[True] < distance[False])
    return result


def compare(train, test, *, mode, n=None):
    if mode == "permuted":
        perm = list(range(n))
        random.Random(13641620 + n).shuffle(perm)
    def data(rows):
        out = []
        for i, (y, seq) in enumerate(rows):
            if n and len(seq) < n:
                continue
            if mode == "majority":
                x = ()
            elif mode == "length":
                x = (len(seq),)
            elif mode == "permuted":
                x = summarize([seq[j] for j in perm])
            else:
                x = summarize(seq[:n])
            out.append((i, (y, x)))
        return out
    tr = data(train)
    te = data(test)
    counts = {k: [sum(y is b for _, (y, _) in rows) for b in (False, True)]
              for k, rows in (("train_eligible", tr), ("test_eligible", te))}
    predicted = [None] * len(test)
    sufficient = min(counts["train_eligible"] + counts["test_eligible"]) >= 5
    if sufficient:
        if mode == "majority":
            fail, ok = counts["train_eligible"]
            estimates = [None if fail == ok else ok > fail] * len(te)
        else:
            estimates = predict_centroid([item for _, item in tr], [item for _, item in te])
        for (i, _), label in zip(te, estimates, strict=True):
            predicted[i] = label
    matrix = {t: {p: 0 for p in ("failure", "success", "abstain")}
              for t in ("failure", "success")}
    for (y, _), p in zip(test, predicted, strict=True):
        matrix["success" if y else "failure"]["abstain" if p is None else
                                               ("success" if p else "failure")] += 1
    fail, ok = [sum(matrix[t].values()) for t in ("failure", "success")]
    return {**counts, "sufficient_class_support": sufficient, "matrix": matrix,
            "false_confirmation_rate": matrix["failure"]["success"]/fail if fail else None,
            "success_confirmation_rate": matrix["success"]["success"]/ok if ok else None,
            "balanced_correct_fraction": ((matrix["failure"]["failure"]/fail +
                                          matrix["success"]["success"]/ok) / 2
                                          if fail and ok else None)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--inventory-only", action="store_true")
    opts = p.parse_args()
    output, trials = read_trials(opts.csv)
    if not opts.inventory_only:
        directions = {}
        for a, b in ((5, 6), (6, 5)):
            runs = {}
            for n in (64, 128, 256):
                for mode in ("ordered", "permuted", "majority"):
                    runs[f"{mode}-{n}"] = compare(trials[a], trials[b], mode=mode, n=n)
            for mode in ("length", "ordered"):
                runs[f"{mode}-offline"] = compare(trials[a], trials[b], mode=mode)
            directions[f"{a}->{b}"] = runs
        output["directions"] = directions
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

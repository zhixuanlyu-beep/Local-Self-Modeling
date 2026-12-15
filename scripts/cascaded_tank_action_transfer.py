"""Frozen pump waveform transfer on the physical cascaded-tank benchmark."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

DIGEST = "eb0fa05851e8a7136846c2e3b61fbef87def78d0852c86ab91b02ac5db541b51"
MODELS = ("hold", "ar", "fir", "arx", "arx-mean")
INIT = 50
SHIFT = 257


def load(path):
    from scipy.io import loadmat
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if sha != DIGEST:
        raise ValueError("source ZIP SHA-256 mismatch")
    with ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("source ZIP CRC failure")
        data = loadmat(BytesIO(archive.read("CascadedTanksFiles/dataBenchmark.mat")))
    signals = tuple(np.asarray(data[k], dtype=float).ravel() for k in ("uEst", "yEst", "uVal", "yVal"))
    if any(x.size != 1024 or not np.isfinite(x).all() for x in signals):
        raise ValueError("recording length or numeric support mismatch")
    if float(data["Ts"].item()) != 4:
        raise ValueError("unexpected sample period")
    return sha, signals


def feature(mode, u, y, t):
    # Oldest to newest, using only the strictly earlier command and output.
    commands = u[t-32:t]
    outputs = y[t-8:t]
    if mode == "ar":
        return outputs
    if mode == "fir":
        return commands
    if mode == "arx":
        return np.concatenate((outputs, commands))
    if mode == "arx-mean":
        return np.concatenate((outputs, [commands.mean()]))
    raise ValueError(f"unknown fitted model: {mode}")


def fit(mode, u, y):
    if mode == "hold":
        return None
    design = np.stack([feature(mode, u, y, t) for t in range(32, len(y))])
    out = y[32:]
    mean, sd = design.mean(axis=0), design.std(axis=0)
    valid = sd > 0
    z = (design[:, valid] - mean[valid]) / sd[valid]
    beta = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ (out - out.mean()))
    return valid, mean[valid], sd[valid], float(out.mean()), beta


def forecast(mode, model, commands, initialize):
    if len(initialize) != INIT:
        raise ValueError("require exactly the frozen number of initialization samples")
    line = np.zeros(len(commands), dtype=float)
    line[:INIT] = initialize
    if mode == "hold":
        line[INIT:] = initialize[-1]
        return line[INIT:], None
    valid, mean, sd, intercept, beta = model
    for t in range(INIT, len(line)):
        x = feature(mode, commands, line, t)
        yhat = float(intercept + ((x[valid] - mean) / sd) @ beta)
        if not np.isfinite(yhat) or abs(yhat) > 1e6:
            return None, t
        line[t] = yhat
    return line[INIT:], None


def metrics(predicted, actual, high, unstable):
    if unstable is not None:
        return {"unstable_at_index": unstable}
    e = predicted - actual
    return {
        "rmse_v": round(float(np.sqrt(np.mean(e**2))), 10),
        "mae_v": round(float(np.mean(np.abs(e))), 10),
        "bias_v": round(float(e.mean()), 10),
        "max_absolute_error_v": round(float(np.max(np.abs(e))), 10),
        "high_output_rmse_v": round(float(np.sqrt(np.mean(e[high]**2))), 10) if high.any() else None,
        "first_forecast_v": round(float(predicted[0]), 10),
    }


def evaluate(sha, signals):
    u_est, y_est, u_test, y_test = signals
    threshold = np.quantile(y_est, .90)
    edited = u_test.copy()
    edited[INIT:] = np.roll(edited[INIT:], SHIFT)
    actual = y_test[INIT:]
    high = actual >= threshold
    values = {}
    for mode in MODELS:
        model = fit(mode, u_est, y_est)
        clean, failed = forecast(mode, model, u_test, y_test[:INIT])
        wrong, failed_wrong = forecast(mode, model, edited, y_test[:INIT])
        if mode in ("hold", "ar") and not (failed == failed_wrong and np.array_equal(clean, wrong)):
            raise AssertionError("command-free baseline reacted to command edit")
        values[mode] = {"recorded_action": metrics(clean, actual, high, failed),
                        "shifted_action": metrics(wrong, actual, high, failed_wrong)}
    return {"source_zip_sha256": sha, "estimation_samples": len(y_est), "test_samples": len(y_test),
            "test_outputs_for_initialization": INIT, "forecast_samples": len(actual),
            "sample_seconds": 4, "suffix_circular_shift_samples": SHIFT,
            "first_actual_v": round(float(actual[0]), 10),
            "high_output_threshold_v": round(float(threshold), 10), "high_output_test_samples": int(high.sum()),
            "models": values}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zip", type=Path)
    args = p.parse_args()
    print(json.dumps(evaluate(*load(args.zip)), sort_keys=True, indent=2))

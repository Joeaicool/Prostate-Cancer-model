"""Frozen MLP and exact single-reference Shapley values in probability space."""
import json
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

_spec = json.loads(Path(__file__).with_name("mlp.json").read_text(encoding="utf-8"))
VERSION = _spec["version"]
FEATURES = tuple(_spec["features"])
CUTOFF = float(_spec["cutoff"])
GLOBAL_SHAP = np.array(_spec["global_mean_abs_shap"])
BOUNDS = dict(zip(FEATURES, _spec["bounds"]))
REFERENCE = np.array(_spec["reference"])
_MEAN = np.array(_spec["mean"])
_SCALE = np.array(_spec["scale"])
_W1, _W2 = map(np.array, _spec["weights"])
_B1, _B2 = map(np.array, _spec["biases"])

if (_spec["source_sha256"] != "d848df4b4439fa1f8e0a5771b3f27404de53fd68b86ec9255a1e3912926e31f8"
        or VERSION != "MLP-Fig6-20260323" or GLOBAL_SHAP.shape != (4,)
        or FEATURES != ("tPSA", "CK_MB", "LDH", "RBC") or _spec["classes"] != [0, 1]
        or CUTOFF != 0.5 or _SCALE.shape != (4,) or not np.all(_SCALE > 0)
        or _W1.shape != (4, 64) or _W2.shape != (64, 1)
        or _B1.shape != (64,) or _B2.shape != (1,)):
    raise ValueError("Incompatible model or preprocessing parameters")


def _row(values):
    if set(values) != set(FEATURES):
        raise ValueError("Enter all four study values.")
    row = np.asarray([values[k] for k in FEATURES], dtype=float)
    if row.shape != (4,) or not np.isfinite(row).all():
        raise ValueError("Each input must be one finite number.")
    for key, value in zip(FEATURES, row):
        low, high = BOUNDS[key]
        if not low <= value <= high:
            raise ValueError(f"{key} is outside the study range ({low:g}–{high:g}).")
    return row


def _probabilities(rows):
    # Same training-only StandardScaler, ReLU and positive-class logistic output
    # for the displayed score and every feature combination in the explanation.
    z = (rows - _MEAN) / _SCALE
    hidden = np.maximum(0.0, z @ _W1 + _B1)
    logits = (hidden @ _W2 + _B2).ravel()
    return np.exp(-np.logaddexp(0.0, -logits))


def predict(values):
    return float(_probabilities(_row(values)[None, :])[0])


def explain(values):
    """Enumerate all 16 coalitions relative to the training medians."""
    row = _row(values)
    n = len(FEATURES)
    masks = np.arange(1 << n)[:, None] & (1 << np.arange(n))
    scores = _probabilities(np.where(masks, row, REFERENCE))
    phi = np.zeros(n)
    for j in range(n):
        others = [k for k in range(n) if k != j]
        for size in range(n):
            for subset in combinations(others, size):
                mask = sum(1 << k for k in subset)
                phi[j] += (scores[mask | (1 << j)] - scores[mask]) / (n * comb(n - 1, size))
    return phi


def psa_response(values):
    """Vary tPSA only. Include the entered value and never extrapolate."""
    row = _row(values)
    low, high = BOUNDS["tPSA"]
    grid = np.unique(np.r_[np.linspace(low, high, 401), row[0]])
    rows = np.tile(row, (grid.size, 1))
    rows[:, 0] = grid
    return grid, _probabilities(rows)

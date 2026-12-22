"""Inference only for the updated four-input research model."""
import hashlib
import json
from pathlib import Path

import numpy as np

_blob = Path(__file__).with_name("index_mlp.json").read_bytes()
if hashlib.sha256(_blob).hexdigest() != "cbae9980a229f5c0155bd55fc8c64dae71ccddfd1bc453f107a70efec4602ae8":
    raise ValueError("This export differs from the locked model.")
_spec = json.loads(_blob)
VERSION = _spec["version"]
FEATURES = tuple(_spec["features"])
CUTOFF = float(_spec["cutoff"])
BOUNDS = dict(zip(FEATURES, _spec["bounds"]))
_MU = np.array(_spec["mean"])
_SD = np.array(_spec["scale"])
_W1, _W2 = map(np.array, _spec["weights"])
_B1, _B2 = map(np.array, _spec["biases"])
_A, _B = _spec["calibration"]


def predict(values):
    """Require observed values for all inputs, on the index visit's scale."""
    if set(values) != set(FEATURES):
        raise ValueError("Enter all four values.")
    row = np.asarray([values[k] for k in FEATURES], dtype=float)
    if row.shape != (4,) or not np.isfinite(row).all():
        raise ValueError("Expected finite numbers.")
    for k, val in zip(FEATURES, row):
        lo, hi = BOUNDS[k]
        if not lo <= val <= hi:
            raise ValueError(f"{k} is outside the study range.")
    hidden = np.maximum(0.0, (row - _MU) / _SD @ _W1 + _B1)
    logit = (hidden @ _W2 + _B2).item()
    raw = np.clip(np.exp(-np.logaddexp(0., -logit)), 1e-7, 1.-1e-7)
    calibrated = _A + _B * (np.log(raw) - np.log1p(-raw))
    return float(np.exp(-np.logaddexp(0., -calibrated)))


def high_risk(score):
    """Compare before display rounding. No input-specific overrides."""
    return score >= CUTOFF

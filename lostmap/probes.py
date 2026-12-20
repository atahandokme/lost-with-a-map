"""Slot-presence probe of Sections 5 and 6: applying it and calibrating it.

The probe has one logistic head per slot on the standardized residual stream at the last token
of the search prompt (the decision site), followed by a Platt map on the logit. It is fit per
checkpoint: a new backbone needs its own probe and its own calibration, and the parameters of one
model must never be applied to another (``SlotPresenceProbe.check_model`` enforces this).

Fitting and layer selection are steps of ``python -m lostmap run --section 5``; this module holds
what the controller and the profiles need at inference time.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .query import LEGAL_SLOTS, PROBE_SLOTS


def _logit(p):
    p = np.asarray(p, float)
    return np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))


def platt_fit(scores, labels, steps=500):
    """Platt map ``sigmoid(a * logit(score) + b)`` fit by damped Newton steps, as in the paper."""
    y = np.asarray(labels, float)
    x = _logit(scores)
    a, b = 1.0, 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(a * x + b)))
        g = p - y
        ga, gb = (g * x).mean(), g.mean()
        h = (p * (1 - p)).mean() + 1e-6
        a -= ga / (h * (x * x).mean() + 1e-6)
        b -= gb / h
    return float(a), float(b)


def platt_apply(score, ab):
    return 1 / (1 + np.exp(-(ab[0] * _logit(score) + ab[1])))


class SlotPresenceProbe:
    """Calibrated probability that each slot is active at one search decision."""

    def __init__(self, mu, sd, weight, bias, platt, layer, slots=PROBE_SLOTS, meta=None):
        self.mu, self.sd = np.asarray(mu, np.float32), np.asarray(sd, np.float32)
        self.weight, self.bias = np.asarray(weight, np.float32), np.asarray(bias, np.float32)
        self.platt, self.layer = (float(platt[0]), float(platt[1])), int(layer)
        self.slots, self.meta = tuple(slots), dict(meta or {})

    @classmethod
    def load(cls, path):
        """Read ``<name>.npz``; metadata comes from ``<name>.json`` next to it when present."""
        path = Path(path)
        z = np.load(path, allow_pickle=False)
        meta_path = path.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        return cls(z["mu"], z["sd"], z["weight"], z["bias"], z["platt"], int(z["layer"]),
                   [str(s) for s in z["slots"]], meta)

    def save(self, path):
        path = Path(path)
        np.savez(path, mu=self.mu, sd=self.sd, weight=self.weight, bias=self.bias,
                 platt=np.asarray(self.platt), layer=np.asarray(self.layer), slots=np.asarray(self.slots))
        path.with_suffix(".json").write_text(json.dumps(self.meta, indent=1))

    @classmethod
    def from_pipeline(cls, npz_path, calibration_path):
        """The calibrated probe written by ``python -m lostmap run --section 5``: the per-layer file
        of ``bp_fit.py`` (``probes/<model>.npz`` and its ``.json``) at the decision layer and Platt
        map of ``CALIBRATION_<model>.json``."""
        npz_path = Path(npz_path)
        z = np.load(npz_path, allow_pickle=False)
        info = json.loads(npz_path.with_suffix(".json").read_text()) if npz_path.with_suffix(".json").exists() else {}
        cal = json.loads(Path(calibration_path).read_text())["S"]
        layer = int(cal["layer"])
        meta = info.get("meta", {})
        return cls(z["MU"][layer], z["SD"][layer], z["W_S"][layer], z["B_S"][layer], cal["platt"], layer,
                   meta.get("slots", PROBE_SLOTS), meta)

    def check_model(self, model_id, revision=None):
        """Refuse to run on a checkpoint the probe was not fit on, and refuse a probe that does not
        say which checkpoint it was fit on. ``model_id`` is a registry key, Hub id or local path."""
        check_identity(self.meta, model_id, revision)

    def raw(self, hidden):
        """Uncalibrated probabilities for the eight slots from the state at ``self.layer``."""
        x = (np.asarray(hidden, np.float32) - self.mu) / self.sd
        return 1 / (1 + np.exp(-(x @ self.weight + self.bias)))

    def posteriors(self, hidden, domain):
        """``{slot: calibrated probability}`` for the slots the domain supports."""
        raw = self.raw(hidden)
        return {s: float(platt_apply(raw[self.slots.index(s)], self.platt))
                for s in LEGAL_SLOTS.get(domain, ()) if s in self.slots}


# ------------------------------------------------------------------ which checkpoint a probe belongs to
def fit_identity(key):
    """What a probe fit for registry model ``key`` records about its checkpoint: the key, the
    weights it was read from (Hub id or ``LOSTMAP_MODEL_PATH_<KEY>`` directory), their revision
    and the hidden size."""
    from . import registry

    path, revision, entry = registry.resolve(key)
    return {"model": key, "hub_id": entry["hub_id"], "weights": str(path), "revision": revision,
            "hidden_size": entry.get("hidden_size")}


def check_identity(meta, model_id, revision=None):
    """Raise unless ``meta`` (a probe's metadata) names the checkpoint ``model_id`` is run with."""
    from . import registry

    meta = dict(meta or {})
    if not meta.get("model"):
        raise ValueError("this probe does not record the checkpoint it was fit on; refit it with "
                         "`python -m lostmap run --section 5` for the model you use")
    key = registry.key_of(model_id) or str(model_id)
    if meta["model"] != key:
        raise ValueError(f"this probe was fit on {meta['model']}; it cannot be used with {model_id}. "
                         "Fit and calibrate a probe for the new model.")
    if key in registry.models():
        now = fit_identity(key)
        # the same weights: same commit when both are known, else the same source; same width always
        fields = ["hidden_size"] + (["revision"] if meta.get("revision") and now["revision"] else ["weights"])
        for field in fields:
            if field in meta and meta[field] != now[field]:
                raise ValueError(f"this probe of {key} was fit with {field} {meta[field]!r}, but {key} now "
                                 f"resolves to {now[field]!r} (check LOSTMAP_MODEL_PATH_{key.upper()}); refit it")
    if revision and meta.get("revision") and revision != meta["revision"]:
        raise ValueError(f"this probe was fit on revision {meta['revision']}, not {revision}")


def check_probe_file(npz_path, key):
    """Check the ``.json`` written next to a pipeline probe file before the file is used for ``key``."""
    info_path = Path(npz_path).with_suffix(".json")
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    try:
        check_identity(info.get("meta"), key)
    except ValueError as e:
        raise SystemExit(f"{npz_path}: {e}")

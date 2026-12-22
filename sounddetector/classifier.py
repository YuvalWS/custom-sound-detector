"""A trained one-vs-rest classifier for one label, on YAMNet embeddings.

Stored as JSON: logistic regression as plain numbers (a few kB, numpy only), boosted trees as
the pickled scikit-learn model (a few hundred kB). Model files are the detector's own, under
its data directory, so unpickling them trusts nothing new.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class TargetModel:
    def __init__(self, data: dict):
        self.data = data
        self.target: str = data["target"]
        self.kind: str = data.get("kind", "logistic")
        self._trees = None
        if self.kind == "boosted_trees":
            import base64
            import pickle

            self._trees = pickle.loads(base64.b64decode(data["trees"]))
        else:
            self.mean = np.asarray(data["mean"], dtype=np.float32)
            self.scale = np.asarray(data["scale"], dtype=np.float32)
            self.coef = np.asarray(data["coef"], dtype=np.float32)
            self.intercept = float(data["intercept"])
        self.threshold = float(data["threshold"])
        # The looser "maybe" threshold (the threshold itself for models trained before it).
        self.maybe_threshold = min(float(data.get("maybe_threshold", self.threshold)), self.threshold)
        # Seconds the score must stay above the threshold (0 for models trained before it).
        self.sustain = float(data.get("sustain", 0.0))
        # The clip check (clipcheck.py), None for models without one. With it, `threshold` is
        # for the whole clip's score; the live detector, which hears one window at a time, has
        # its own, stricter threshold.
        self.check: dict | None = data.get("check")
        self.live_threshold = float(data.get("live_threshold", self.threshold))
        self.yamnet_sha256: str = data.get("yamnet_sha256", "")
        self.trained_at: str = data.get("trained_at", "")

    def predict(self, embeddings: np.ndarray) -> np.ndarray:
        if self._trees is not None:
            return self._trees.predict_proba(np.atleast_2d(embeddings).astype(np.float32))[:, 1]
        x = (np.atleast_2d(embeddings) - self.mean) / self.scale
        z = x @ self.coef + self.intercept
        return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))

    @classmethod
    def load(cls, path) -> TargetModel:
        return cls(json.loads(Path(path).read_text()))

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data))
        tmp.replace(path)


def model_path(data_dir, target: str) -> Path:
    return Path(data_dir) / "models" / f"{target}.json"


def report_path(data_dir, target: str) -> Path:
    return Path(data_dir) / "reports" / f"{target}.json"


def history_dir(data_dir) -> Path:
    return Path(data_dir) / "models" / "history"


def _check_id(model_id: str) -> None:
    if not model_id or not all(c.isalnum() or c in "-_" for c in model_id):
        raise ValueError("invalid model id")


def archive_current(data_dir, target: str) -> str | None:
    """Move the active model (and its report) to the history; returns its id there."""
    path = model_path(data_dir, target)
    if not path.exists():
        return None
    history = history_dir(data_dir)
    history.mkdir(parents=True, exist_ok=True)
    model_id = f"{target}-{datetime.fromtimestamp(path.stat().st_mtime):%Y%m%d-%H%M%S}"
    base, n = model_id, 1
    while (history / f"{model_id}.json").exists():
        model_id, n = f"{base}-{n}", n + 1
    path.replace(history / f"{model_id}.json")
    rp = report_path(data_dir, target)
    if rp.exists():
        rp.replace(history / f"{model_id}.report.json")
    return model_id


def archive_candidate(data_dir, model: TargetModel, report: dict) -> str:
    """Keep a freshly trained model that was not made active, in the history with its report.

    It is listed like any previous model, and "Make active" switches to it.
    """
    history = history_dir(data_dir)
    history.mkdir(parents=True, exist_ok=True)
    base = model_id = f"{model.target}-{datetime.now():%Y%m%d-%H%M%S}"
    n = 1
    while (history / f"{model_id}.json").exists():
        model_id, n = f"{base}-{n}", n + 1
    model.save(history / f"{model_id}.json")
    (history / f"{model_id}.report.json").write_text(json.dumps(report, indent=1))
    return model_id


def active_data(data_dir, target: str) -> dict | None:
    """The active model's file content (without loading its classifier), or None."""
    return _read(model_path(data_dir, target))


def last_training_set(data_dir, target: str) -> dict[str, tuple] | None:
    """What the most recent training of `target` learned from, whether or not it became active:
    {clip id: (label, span or None)}. None when the target was never trained."""
    files = [model_path(data_dir, target)]
    history = history_dir(data_dir)
    if history.exists():
        files += [p for p in history.glob(f"{target}-*.json") if not p.name.endswith(".report.json")]
    newest = None
    for p in files:
        data = _read(p)
        if data and data.get("target") == target and (newest is None or
                                                       data.get("trained_at", "") > newest.get("trained_at", "")):
            newest = data
    if newest is None:
        return None
    return {row[0]: (row[1], tuple(row[2]) if len(row) > 2 else None) for row in newest.get("training_set", [])}


def _summary(data: dict, report: dict | None) -> dict:
    s = data.get("summary") or {}
    activation = (report or {}).get("activation") or {}
    out = {"trained_at": data.get("trained_at"), "threshold": data.get("threshold"),
           "maybe_threshold": data.get("maybe_threshold"), "sustain": data.get("sustain", 0.0),
           "clips": s.get("clips"), "positive_clips": s.get("positive_clips"), "cv": s.get("cv"),
           "has_report": report is not None, "yamnet_sha256": data.get("yamnet_sha256", ""),
           "model": data.get("kind", "logistic"),
           # Why a model trained by itself did not become active (None: it did, or it is older than the rule).
           "kept_out": None if activation.get("activated", True) else activation.get("reason")}
    rule = (report or {}).get("threshold_rule") or s.get("threshold_rule") or {}
    out["false_alarms_per_week"] = rule.get("estimated_per_week")
    return out


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def list_models(data_dir, target: str) -> list[dict]:
    """The active model, then the previous ones, newest first."""
    out = []
    active = _read(model_path(data_dir, target))
    if active:
        out.append({"id": "active", "active": True, **_summary(active, _read(report_path(data_dir, target)))})
    history = history_dir(data_dir)
    rows = []
    for p in history.glob(f"{target}-*.json") if history.exists() else []:
        if p.name.endswith(".report.json"):
            continue
        data = _read(p)
        if data and data.get("target") == target:
            rows.append({"id": p.stem, "active": False,
                         **_summary(data, _read(p.with_name(f"{p.stem}.report.json")))})
    rows.sort(key=lambda r: r.get("trained_at") or "", reverse=True)
    return out + rows


def model_report(data_dir, target: str, model_id: str = "active") -> dict | None:
    if model_id == "active":
        return _read(report_path(data_dir, target))
    _check_id(model_id)
    return _read(history_dir(data_dir) / f"{model_id}.report.json")


def load_model(data_dir, target: str, model_id: str = "active") -> TargetModel:
    """The active model ("active") or one from the history, loaded without activating it."""
    if model_id == "active":
        return TargetModel.load(model_path(data_dir, target))
    _check_id(model_id)
    return TargetModel.load(history_dir(data_dir) / f"{model_id}.json")


def activate(data_dir, target: str, model_id: str, yamnet_sha256: str) -> str | None:
    """Make a previous model the active one; the active one goes to the history (its id is returned)."""
    _check_id(model_id)
    src = history_dir(data_dir) / f"{model_id}.json"
    data = _read(src)
    if not data or data.get("target") != target:
        raise KeyError(model_id)
    if data.get("yamnet_sha256") and data["yamnet_sha256"] != yamnet_sha256:
        raise ValueError("that model was trained on a different YAMNet file")
    archived = archive_current(data_dir, target)
    src.replace(model_path(data_dir, target))
    rep = src.with_name(f"{model_id}.report.json")
    if rep.exists():
        report_path(data_dir, target).parent.mkdir(parents=True, exist_ok=True)
        rep.replace(report_path(data_dir, target))
        report = _read(report_path(data_dir, target))
        if report is not None and "activation" in report:  # no longer "kept out": it was chosen
            report["activation"] = {"activated": True, "reason": "made active by hand"}
            report_path(data_dir, target).write_text(json.dumps(report, indent=1))
    # A new modification time, so a running detector reloads it.
    model_path(data_dir, target).touch()
    return archived


def load_targets(data_dir, targets, yamnet_sha256: str, thresholds: dict | None = None) -> dict:
    """Load the models of the configured targets that exist and match the YAMNet file."""
    models = {}
    for target in targets:
        path = model_path(data_dir, target)
        if not path.exists():
            continue
        model = TargetModel.load(path)
        if model.yamnet_sha256 and model.yamnet_sha256 != yamnet_sha256:
            log.error("%s: trained on a different YAMNet file; retrain it", path)
            continue
        if thresholds and target in thresholds:
            model.threshold = float(thresholds[target])
            model.maybe_threshold = min(model.maybe_threshold, model.threshold)
            model.live_threshold = max(model.live_threshold, model.threshold) if model.check else model.threshold
        models[target] = model
    return models

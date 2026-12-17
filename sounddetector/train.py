"""Train a one-vs-rest classifier for one label, and report where it gets confused.

Positives are clips labeled with the target. Negatives are all other labeled clips
(`not_knock` and every category). `unsure` and unlabeled clips are left out. A clip with a
marked span (the part the label is about) contributes only the windows inside it.

Evaluation is cross-validated by clip, so windows of one clip never sit on both sides.
It scores every window of a held-out clip, as the live detector hears it, and a clip's score
is the level its window scores stay at for `sustain` seconds (features.sustained_score).
Training tries a few sustain lengths and keeps the one that finds the most clips within the
false-alarm budget; the live detector applies the same rule.

Every training clip is also learned from quieter copies of itself, mixed with real background
noise (features.quieter_copies): a soft knock is a loud knock heard from further away. Only
the training side of each fold gets them; clips are always scored as they were recorded.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from .classifier import (
    TargetModel,
    active_data,
    archive_candidate,
    archive_current,
    last_training_set,
    model_path,
)
from .config import NOT_KNOCK, UNSURE
from .features import SUSTAIN_OPTIONS, audible, clip_features, quieter_copies, sustained_score, training_windows
from .store import ClipStore

log = logging.getLogger(__name__)


class NotEnoughData(Exception):
    pass


MODEL_KINDS = ("boosted_trees", "logistic")


def _fit(X, y, C, kind="logistic"):
    """Fit the window classifier: plain parameters for logistic regression, the fitted trees otherwise."""
    if kind == "boosted_trees":
        from sklearn.ensemble import HistGradientBoostingClassifier

        # A few hundred shallow trees, each correcting the ones before it. On 1,152 clips (88
        # knocks, 2026-12-03) it found 62 knocks in the fair test against 55 for logistic
        # regression, at the same 3 labeled false alarms (mean of 3 splits).
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced",
                                             random_state=0)
        clf.fit(X, y)
        return clf
    from sklearn.linear_model import LogisticRegression

    mean = X.mean(axis=0)
    scale = X.std(axis=0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    clf.fit((X - mean) / scale, y)
    return mean, scale, clf.coef_[0], float(clf.intercept_[0])


def _predict(params, X):
    if not isinstance(params, tuple):
        return params.predict_proba(np.asarray(X, dtype=np.float32))[:, 1]
    mean, scale, coef, b = params
    z = ((X - mean) / scale) @ coef + b
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def is_better(candidate: dict, active: dict) -> tuple[bool, str]:
    """Whether a freshly trained model should replace the active one, and why (or why not).

    Both are judged by their own fair test (cross-validation on the clips each was trained
    with), at the false-alarm budget each chose its threshold for. The new one has seen more
    labels, and is usually measured on harder clips, so a tie goes to it; any fewer knocks
    found, or a budget it cannot meet, keeps the active model.

    `candidate` is the training report, `active` the active model file's "summary".
    """
    c_cv, a_cv = candidate.get("cv") or {}, active.get("cv") or {}
    c_rule, a_rule = candidate.get("threshold_rule") or {}, active.get("threshold_rule") or {}
    if "recall" not in a_cv:
        return True, "the active model has no fair-test numbers to compare with"
    if candidate.get("folds", 2) < 2 or "recall" not in c_cv:
        return False, "too few labeled clips to test the new model"
    c_found, a_found = round(c_cv["recall"] * 100), round(a_cv["recall"] * 100)
    numbers = f"finds {c_found}% of knocks, the active one {a_found}%"
    if a_rule.get("met", True) and not c_rule.get("met", True):
        return False, f"it cannot meet the false-alarm budget ({numbers})"
    if c_rule.get("met", True) and not a_rule.get("met", True):
        return True, f"it meets the false-alarm budget and the active one does not ({numbers})"
    if round(c_cv["recall"], 3) != round(a_cv["recall"], 3):
        better = c_cv["recall"] > a_cv["recall"]
        return better, f"{'better' if better else 'worse'}: {numbers}"
    c_fa, a_fa = c_rule.get("estimated_per_week"), a_rule.get("estimated_per_week")
    if c_fa is not None and a_fa is not None and c_fa > a_fa:
        return False, f"as many knocks found ({c_found}%) but more false alarms a week ({c_fa} against {a_fa})"
    return True, f"as good as the active one ({c_found}% found), and it has seen more labels"


def labeled_since_training(store: ClipStore, data_dir, target: str) -> int | None:
    """How many labeled clips are new or relabeled or re-marked since the last training of
    `target` (active or not); None if it was never trained."""
    learned = last_training_set(data_dir, target)
    if learned is None:
        return None
    return sum(1 for m in store.all()
               if m.get("label") and m["label"] != UNSURE
               and learned.get(m["id"]) != (m["label"], tuple(m["span"]) if m.get("span") else None))


def _events_per_day(store: ClipStore) -> float | None:
    """Sounds heard per day: counted by the service, else estimated from the saved live clips."""
    counted = store.events_per_day()
    if counted:
        return counted
    today = datetime.now().astimezone().strftime("%Y-%m-%d")
    per_day: dict[str, int] = {}
    for m in store.all():
        if not m.get("imported_from"):
            per_day[m["day"]] = per_day.get(m["day"], 0) + 1
    full = [n for d, n in per_day.items() if d != today]
    return float(np.median(full)) if full else None


GRID = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.96, 0.98, 0.99)  # thresholds the report tabulates
FLOOR = 0.5  # where the model itself starts to say "yes"; the budget can only raise it
MAYBE_FLOOR = 0.2  # the "maybe" threshold may go lower: it is a quiet heads-up, not an alarm


def _model_fields(final) -> dict:
    """What the detector needs to run the model, for the JSON model file."""
    if isinstance(final, tuple):
        mean, scale, coef, b = final
        return {"kind": "logistic", "mean": mean.round(6).tolist(), "scale": scale.round(6).tolist(),
                "coef": np.asarray(coef).round(6).tolist(), "intercept": b}
    import base64
    import pickle

    return {"kind": "boosted_trees", "trees": base64.b64encode(pickle.dumps(final)).decode()}


def budget_threshold(neg_scores: np.ndarray, events_per_day: float | None, budget_per_week: float,
                     floor: float = FLOOR) -> dict:
    """The lowest threshold (so the most knocks found) whose false alarms fit the weekly budget.

    Never below FLOOR: the labeled sounds are not every sound there is, and a low threshold
    would let kinds of sound nobody labeled alarm.

    The labeled everyday sounds are a sample of what the detector hears: if a share p of them
    would alarm, that is p * events_per_day * 7 false alarms a week. With few labeled sounds
    p is coarse, so the result says how many would be needed to check the budget at all.
    """
    n = len(neg_scores)
    allowed = int(np.floor(budget_per_week / 7.0 / events_per_day * n)) if events_per_day and n else 0
    ranked = np.sort(neg_scores)[::-1]
    t = floor if allowed >= n else float(np.ceil(ranked[allowed] * 100 + 1e-6) / 100)  # just above it
    t = round(min(max(t, floor), 0.99), 2)
    above = int(np.sum(neg_scores >= t))
    rule = {"budget_per_week": budget_per_week, "events_per_day": events_per_day,
            "everyday_sounds": n, "allowed_among_them": allowed, "above_threshold": above,
            "met": above <= allowed}
    if events_per_day and n:
        week = events_per_day * 7
        rule["estimated_per_week"] = round(above / n * week, 2)
        # One false alarm among the labeled sounds already means this many a week.
        rule["resolution_per_week"] = round(week / n, 2)
        rule["sounds_needed"] = int(np.ceil(week / budget_per_week))
    return {"threshold": t, "rule": rule}


def noise_pool(store: ClipStore, clips: list[dict], gate: float | None, size: int = 40) -> list[np.ndarray]:
    """Real background to mix into quieter copies: the quietest clips labeled not_knock."""
    limit = (gate if gate is not None else -45.0) + 3
    quiet = [m for m in clips if m["label"] == NOT_KNOCK and m.get("peak_dbfs") is not None
             and m["peak_dbfs"] < limit]
    out = []
    for m in sorted(quiet, key=lambda m: m["id"])[:size]:
        try:
            out.append(store.samples(m["id"]).astype(np.float64))
        except (OSError, ValueError, KeyError):
            continue
    return out


def options(cfg: dict) -> dict:
    """train() keyword arguments from the config."""
    t = cfg["training"]
    return {"C": float(t["C"]), "min_pos": int(t["min_positive_clips"]), "min_neg": int(t["min_negative_clips"]),
            "false_alarms_per_week": float(t["false_alarms_per_week"]),
            "maybe_per_week": float(t["maybe_per_week"]),
            "model": t.get("model") if t.get("model") in MODEL_KINDS else "logistic",
            "quieter_db": [float(g) for g in t.get("quieter_copies_db") or []],
            "min_dbfs": float(cfg["collection"]["min_dbfs"])}


def train(store: ClipStore, yamnet, target: str, data_dir, C: float = 1.0, min_pos: int = 5,
          min_neg: int = 10, false_alarms_per_week: float = 1.0, maybe_per_week: float = 7.0,
          quieter_db=(), min_dbfs: float | None = None, progress=None, model: str = "logistic",
          activate: str = "if_better") -> dict:
    """Train a model and return the report (report["activation"] says what became of the model).

    With activate="if_better" the new model becomes the active one, <data_dir>/models/<target>.json,
    only if is_better() says so; otherwise it is kept in the history, and "Make active" can still
    switch to it. activate="always" skips the comparison.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    say = progress or (lambda msg: log.info(msg))
    clips = [m for m in store.all() if m.get("label") and m["label"] != UNSURE]
    pos_clips = [m for m in clips if m["label"] == target]
    neg_clips = [m for m in clips if m["label"] != target]
    if len(pos_clips) < min_pos or len(neg_clips) < min_neg:
        raise NotEnoughData(f"need at least {min_pos} '{target}' clips and {min_neg} other labeled clips; "
                            f"have {len(pos_clips)} and {len(neg_clips)}")

    say(f"computing features for {len(clips)} labeled clips")
    X, y, groups = [], [], []
    used, full = [], []  # full: every window of each clip (embeddings, starts), for scoring
    extra: list = []  # the training windows of each clip's quieter copies
    noise = noise_pool(store, clips, min_dbfs) if quieter_db else []
    t0 = time.time()
    for i, meta in enumerate(clips):
        try:
            feats = clip_features(store, yamnet, meta["id"])
        except (OSError, ValueError, KeyError) as exc:
            say(f"skipping {meta['id']}: {exc}")
            continue
        copies = []
        if quieter_db:
            try:
                copies = audible(quieter_copies(store, yamnet, meta["id"], quieter_db, noise), min_dbfs)
            except (OSError, ValueError, KeyError) as exc:
                say(f"no quieter copies of {meta['id']}: {exc}")
        extra.append([c["emb"][training_windows(c, meta.get("span"))].astype(np.float32) for c in copies])
        sel = training_windows(feats, meta.get("span"))
        X.append(feats["emb"][sel].astype(np.float32))
        y += [meta["label"] == target] * len(sel)
        groups += [len(used)] * len(sel)
        used.append(meta)
        full.append((feats["emb"].astype(np.float32), np.asarray(feats["starts"], dtype=np.float64)))
        if (i + 1) % 50 == 0:
            say(f"  {i + 1}/{len(clips)} clips")
    X = np.concatenate(X)
    y = np.array(y, dtype=bool)
    groups = np.array(groups)
    truth = np.array([m["label"] == target for m in used])
    n_extra = sum(len(e) for c in extra for e in c)
    say(f"features ready in {time.time() - t0:.0f}s: {len(X)} windows from {len(used)} clips"
        + (f", {n_extra} more from quieter copies" if quieter_db else ""))

    def fit(clip_ids) -> tuple:
        """Fit on these clips' windows plus their quieter copies."""
        mask = np.isin(groups, clip_ids)
        parts = [X[mask]] + [e for g in clip_ids for e in extra[g]]
        labels = [y[mask]] + [np.full(len(e), truth[g]) for g in clip_ids for e in extra[g]]
        return _fit(np.concatenate(parts), np.concatenate(labels), C, model)

    n_splits = int(min(5, truth.sum(), (~truth).sum()))
    oof_probs: list = [np.zeros(1)] * len(used)  # held-out window scores of each clip
    if n_splits >= 2:
        say(f"cross-validating ({n_splits} folds)")
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
        for tr, te in cv.split(X, y, groups):
            params = fit(np.unique(groups[tr]))
            for g in np.unique(groups[te]):
                oof_probs[g] = _predict(params, full[g][0])
    # Every labeled non-target clip counts as an everyday sound, imported ones too: an imported
    # recording that scores high is a false alarm waiting to happen (and errs on the safe side).
    epd = _events_per_day(store)
    sustain_options = []
    if n_splits >= 2:
        best = None
        for sustain in SUSTAIN_OPTIONS:
            scores = np.array([sustained_score(p, full[i][1], sustain) for i, p in enumerate(oof_probs)])
            c = budget_threshold(scores[~truth], epd, float(false_alarms_per_week))
            found = int(np.sum(scores[truth] >= c["threshold"]))
            false = int(np.sum(scores[~truth] >= c["threshold"]))
            # What other thresholds would do at this sustain: for choosing an override by hand.
            grid = [{"threshold": t, "found": int(np.sum(scores[truth] >= t)),
                     "false_alarms": int(np.sum(scores[~truth] >= t))} for t in GRID]
            sustain_options.append({"sustain": sustain, "threshold": c["threshold"], "found": found,
                                    "false_alarms": false, "grid": grid})
            # Within the budget, the most found. When no sustain fits it, the fewest false alarms:
            # a budget that can't be met must not end up as the noisiest setting.
            met = c["rule"]["met"]
            key = (True, found, -false) if met else (False, -false, found)
            if best is None or key > best[0]:
                best = (key, sustain, scores, c)
        _, sustain, oof, choice = best
        # Heads-ups on top of the alarms: a budget of its own below the alarm budget would put
        # the "maybe" threshold above the alarm threshold, where it means nothing.
        maybe = budget_threshold(oof[~truth], epd, float(false_alarms_per_week) + float(maybe_per_week),
                                 floor=MAYBE_FLOOR)
        say("sustain: " + ", ".join(f"{o['sustain']:.1f}s finds {o['found']}, {o['false_alarms']} false"
                                    for o in sustain_options) + f"; using {sustain:.1f}s")
    else:
        sustain, oof = 0.0, np.zeros(len(used))
        choice = {"threshold": 0.5, "rule": {"note": "too few clips to cross-validate"}}
        maybe = {"threshold": 0.5, "rule": choice["rule"]}
    threshold = choice["threshold"]
    maybe_threshold = min(maybe["threshold"], threshold)
    maybe_found = int(np.sum(oof[truth] >= maybe_threshold))
    maybe_false = int(np.sum(oof[~truth] >= maybe_threshold))

    say("training the final model on all clips")
    final = fit(np.arange(len(used)))

    pred = oof >= threshold
    tp, fp, fn = int(np.sum(pred & truth)), int(np.sum(pred & ~truth)), int(np.sum(~pred & truth))
    per_label: dict[str, dict] = {}
    for meta, score, hit in zip(used, oof, pred, strict=True):
        row = per_label.setdefault(meta["label"], {"clips": 0, "scores": [], "above": 0})
        row["clips"] += 1
        row["scores"].append(float(score))
        row["above"] += int(hit)
    categories = []
    for label, row in sorted(per_label.items(), key=lambda kv: (kv[0] != target, -np.mean(kv[1]["scores"]))):
        s = np.array(row["scores"])
        categories.append({
            "label": label,
            "clips": row["clips"],
            "mean_score": round(float(s.mean()), 3),
            "max_score": round(float(s.max()), 3),
            # For the target: clips recognised. For anything else: clips that would be false alarms.
            "above_threshold": row["above"],
        })
    clip_scores = sorted(({"id": m["id"], "label": m["label"], "score": round(float(s), 3)}
                          for m, s in zip(used, oof, strict=True)),
                         key=lambda r: -r["score"])
    confusing = [r for r in clip_scores if (r["label"] == target) != (r["score"] >= threshold)]

    trained_at = datetime.now().astimezone().isoformat(timespec="seconds")
    report = {
        "target": target,
        "trained_at": trained_at,
        "clips": len(used),
        "positive_clips": int(truth.sum()),
        "negative_clips": int((~truth).sum()),
        "windows": int(len(X)),
        "folds": n_splits,
        "threshold": threshold,
        "sustain": sustain,
        "sustain_options": sustain_options,
        "threshold_rule": choice["rule"],
        # A looser "maybe" threshold, for a quiet heads-up: soft knocks score between the two.
        "maybe": {"threshold": maybe_threshold, "found": maybe_found, "false_alarms": maybe_false,
                  "rule": maybe["rule"]},
        "quieter_copies_db": list(quieter_db),
        "model": model,
        "cv": {"true_positives": tp, "false_positives": fp, "missed": fn,
               "precision": round(tp / max(1, tp + fp), 3), "recall": round(tp / max(1, tp + fn), 3)},
        "categories": categories,
        "confusing": confusing[:100],
        "clip_scores": clip_scores,
        "unspecified_negatives": per_label.get(NOT_KNOCK, {}).get("clips", 0) if target != NOT_KNOCK else 0,
    }
    data = {
        "target": target,
        "trained_at": trained_at,
        "threshold": threshold,
        "maybe_threshold": maybe_threshold,
        "sustain": sustain,
        **_model_fields(final),
        "yamnet_sha256": yamnet.sha256,
        "C": C,
        "summary": {k: report[k] for k in ("clips", "positive_clips", "negative_clips", "cv", "sustain",
                                           "threshold_rule", "model", "folds")},
        # Which recordings, with the label each had then: a model stays traceable after a
        # label changes or a clip is deleted.
        "training_set": [[m["id"], m["label"], *([m["span"]] if m.get("span") else [])] for m in used],
    }
    trained = TargetModel(data)
    path = model_path(data_dir, target)
    report_path = Path(data_dir) / "reports" / f"{target}.json"
    current = active_data(data_dir, target)
    if activate == "always" or current is None:
        become, why = True, "the first model" if current is None else "activation was forced"
    elif current.get("yamnet_sha256") and current["yamnet_sha256"] != yamnet.sha256:
        become, why = True, "the active model was trained on a different YAMNet file"
    else:
        become, why = is_better(report, current.get("summary") or {})
    report["activation"] = {"activated": become, "reason": why}
    if become:
        archive_current(data_dir, target)  # keep the previous model, and the report that came with it
        trained.save(path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=1))
        saved = f"saved {path}"
    else:
        saved = f"new model kept as {archive_candidate(data_dir, trained, report)}"
    rule = choice["rule"]
    fa = f"about {rule['estimated_per_week']} false alarms a week" if "estimated_per_week" in rule else \
        "false alarm rate unknown until a full day of listening is counted"
    say(f"{saved}: threshold {threshold} held for {sustain:.1f}s, finds {round(100 * report['cv']['recall'])}% of "
        f"{target} clips, {fa}")
    say(("the new model is now active: " if become else "the active model stays, the new one is NOT used: ") + why)
    mrule = maybe["rule"]
    say(f"maybe threshold {maybe_threshold}: finds {maybe_found} of {int(truth.sum())}, {maybe_false} labeled sounds "
        f"above it" + (f", about {mrule['estimated_per_week']} a week" if "estimated_per_week" in mrule else ""))
    return report


def score_with_every_model(store: ClipStore, yamnet, data_dir, target: str, clip_id: str) -> list[dict]:
    """What the active model and each previous one make of one clip, newest first.

    "trained_on" is the label a model learned this clip with, or None if it never saw it (the
    only case where its score says how it would have done on a new sound).
    """
    from .classifier import list_models, load_model

    feats = clip_features(store, yamnet, clip_id)
    emb = feats["emb"].astype(np.float32)
    out = []
    for row in list_models(data_dir, target):
        model = load_model(data_dir, target, row["id"])
        score = sustained_score(model.predict(emb), feats["starts"], model.sustain)
        out.append({"id": row["id"], "active": row["active"], "trained_at": model.trained_at,
                    "kind": model.kind, "score": round(float(score), 3), "threshold": model.threshold,
                    "maybe_threshold": model.maybe_threshold,
                    "verdict": "alarm" if score >= model.threshold else
                    "maybe" if score >= model.maybe_threshold else "no",
                    "trained_on": next((r[1] for r in model.data.get("training_set", []) if r[0] == clip_id), None)})
    return out


RESCORE_SCOPES = ("recent", "all", "none")


def rescore_ids(store: ClipStore, scope: str = "recent", hours: float = 24) -> list[str]:
    """The clips to rescore after training: "recent" is the labeled ones and those recorded
    in the last `hours`; "all" every clip; "none" none."""
    if scope not in RESCORE_SCOPES:
        raise ValueError(f"rescore: one of {', '.join(RESCORE_SCOPES)}")
    if scope == "none":
        return []
    metas = store.all()
    if scope == "all":
        return [m["id"] for m in metas]
    since = datetime.now().astimezone() - timedelta(hours=hours)
    out = []
    for m in metas:
        try:
            recent = datetime.fromisoformat(m["recorded_at"]) >= since
        except (KeyError, TypeError, ValueError):
            recent = False
        if m.get("label") or recent:
            out.append(m["id"])
    return out


def rescore(store: ClipStore, yamnet, models: dict, progress=None, suggester=None, ids=None) -> int:
    """Recompute model scores and label suggestions of the given clips (all by default)."""
    say = progress or (lambda msg: log.info(msg))
    from .app import model_outputs

    n = 0
    for clip_id in [m["id"] for m in store.all()] if ids is None else ids:
        try:
            feats = clip_features(store, yamnet, clip_id)
            store.update(clip_id, **model_outputs(models, feats, store.samples(clip_id), suggester))
            n += 1
        except (OSError, ValueError, KeyError):
            continue
        if n % 200 == 0:
            say(f"  rescored {n} clips")
    say(f"rescored {n} clips")
    return n

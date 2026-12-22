"""The clip check: a second, small model that judges a whole clip once its sound has ended.

The window classifier hears about one second at a time, so it can't tell a series of knocks
from footsteps, which sound alike hit by hit. This check looks at the whole clip: how the
window scores behave, and the rhythm of the hits (how many, how evenly spaced, how sharply
they start and fade, how low they are, how far above the background). It is a logistic
regression on a handful of numbers, on purpose: with about a hundred knocks, anything larger
would learn those knocks by heart.
"""

from __future__ import annotations

import numpy as np

from . import SAMPLE_RATE
from .features import sustained_score

FRAME = SAMPLE_RATE // 100  # 10 ms
SCORE_FEATURES = ("best", "held_0.2", "held_0.4", "held_0.6", "top3", "windows_above_half")
RHYTHM_FEATURES = ("hits", "knock_gaps", "gap", "gap_spread", "fade", "attack", "low_level", "high_level",
                   "low_minus_high", "above_background", "loud_share", "seconds")
FEATURES = SCORE_FEATURES + RHYTHM_FEATURES
C = 0.1  # strong regularisation: see above

_filters = None


def _band_levels(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Level in dB of every 10 ms frame, in the band of a knock (80-800 Hz) and above 2 kHz."""
    from scipy.signal import butter, sosfilt

    global _filters
    if _filters is None:
        _filters = (butter(4, [80, 800], "bandpass", fs=SAMPLE_RATE, output="sos"),
                    butter(4, 2000, "highpass", fs=SAMPLE_RATE, output="sos"))
    out = []
    for sos in _filters:
        z = sosfilt(sos, x)
        n = len(z) // FRAME
        out.append(10 * np.log10(np.mean(z[:n * FRAME].reshape(n, FRAME) ** 2, axis=1) + 1))
    return out[0], out[1]


def rhythm(samples: np.ndarray) -> np.ndarray:
    """RHYTHM_FEATURES of a clip."""
    from scipy.signal import find_peaks

    x = np.asarray(samples, dtype=np.float64)
    if len(x) < 10 * FRAME:
        x = np.pad(x, (0, 10 * FRAME - len(x)))
    low, high = _band_levels(x)
    background = np.percentile(low, 20)
    hits, _ = find_peaks(low, prominence=6, distance=6, height=low.max() - 15)
    gaps = np.diff(hits) * FRAME / SAMPLE_RATE
    gaps = gaps[(gaps > 0.08) & (gaps < 0.5)]  # as far apart as the hits of one knock
    fade = [low[p] - low[min(p + 8, len(low) - 1)] for p in hits]
    attack = [low[p] - low[max(p - 3, 0)] for p in hits]
    return np.array([
        len(hits), len(gaps), np.median(gaps) if len(gaps) else 1.0,
        np.std(gaps) / np.mean(gaps) if len(gaps) > 1 else 1.0,
        np.mean(fade) if fade else 0.0, np.mean(attack) if attack else 0.0,
        low.max(), high.max(), low.max() - high.max(), low.max() - background,
        (low > low.max() - 10).mean(), len(x) / SAMPLE_RATE])


def score_features(probs: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """SCORE_FEATURES of a clip's window scores, as log-odds so 0.98 and 0.999 stay apart."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-4, 1 - 1e-4)
    if not len(p):
        p, starts = np.array([1e-4]), np.zeros(1)
    odds = np.log(p / (1 - p))
    return np.array([*(sustained_score(odds, starts, s) for s in (0.0, 0.2, 0.4, 0.6)),
                     np.sort(odds)[::-1][:3].mean(), (odds > 0).sum()])


def features(probs, starts, samples) -> np.ndarray:
    return np.concatenate([score_features(probs, starts), rhythm(samples)])


def fit(X: np.ndarray, y: np.ndarray) -> dict:
    """The check's parameters, as plain numbers for the JSON model file."""
    from sklearn.linear_model import LogisticRegression

    mean, scale = X.mean(axis=0), X.std(axis=0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit((X - mean) / scale, y)
    return {"features": list(FEATURES), "mean": mean.tolist(), "scale": scale.tolist(),
            "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0])}


def predict(check: dict, X: np.ndarray) -> np.ndarray:
    z = (np.atleast_2d(X) - np.asarray(check["mean"])) / np.asarray(check["scale"])
    return 1.0 / (1.0 + np.exp(-np.clip(z @ np.asarray(check["coef"]) + check["intercept"], -50, 50)))


def clip_score(model, probs: np.ndarray, starts: np.ndarray, samples: np.ndarray) -> float:
    """A clip's score by a model: its clip check when it has one, else its sustained window score."""
    if model.check is None:
        return sustained_score(probs, starts, model.sustain)
    return float(predict(model.check, features(probs, starts, samples))[0])

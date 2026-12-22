"""Configuration: a YAML file deep-merged over the defaults below."""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path

import yaml

# Labels with a fixed meaning. Everything else is a user category, and every category
# except the target counts as a negative when a model for that target is trained.
KNOCK = "knock"
NOT_KNOCK = "not_knock"
UNSURE = "unsure"  # kept, but never used for training

# Whose door a sound was at. Not a label: a knock next door is still a knock, and calling it
# "not a knock" would teach the model to miss the ones here.
OURS = "ours"
NEIGHBOUR = "neighbour"
DOORS = (OURS, NEIGHBOUR)

DEFAULT_CATEGORIES = [
    "footsteps",
    "voice",
    "keys",
    "lock_motor",
    "door",
    "doorbell_chime",
    "elevator",
    "vehicle",
    "animal",
    "rain_wind",
    "music",
    "other",
]

LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,31}$")

DEFAULTS: dict = {
    "data_dir": "/var/lib/sound-detector",
    # YAMNet .tflite used to compute features. Default: <data_dir>/yamnet.tflite
    "yamnet_model": None,
    "source": {
        # A name for this microphone, used in clip ids and MQTT topics.
        "name": "front_door",
        # Anything ffmpeg can read: rtsp://, http(s)://, a file path. Without a login in it:
        # put the login in username/password below, which are percent-encoded for you.
        "url": None,
        "username": None,
        "password": None,
        # Seconds without audio before ffmpeg is restarted.
        "stall_timeout": 15,
        "reconnect_delay": 5,
    },
    "collection": {
        # Which sounds to save as clips:
        #   all   - every sound event above the noise threshold (to collect training data)
        #   debug - only what the knock model detects, or what it hears as its sound in any 0.96 s
        #           window at debug_min_score or more (or a clip score at its "maybe" threshold)
        #   off   - none (and so nothing is published per clip on MQTT)
        # None: from the older `enabled` key (true: all, false: debug).
        "mode": None,
        "enabled": True,
        # Debug mode keeps a sound when any window of it scores at least this, held or not: a
        # knock the live detector missed because it didn't stay above its threshold long enough.
        # Not set by training, unlike the thresholds. 1.0 keeps only detections and maybes.
        "debug_min_score": 0.5,
        # A sound event starts when the 50 ms level rises this many dB above the
        # background (the median level of the last background_window seconds)...
        "trigger_db": 15.0,
        # ...and is at least this loud (dBFS). Use `sound-detector check` to see your levels.
        "min_dbfs": -45.0,
        # It lasts while the level stays release_db above the background.
        "release_db": 6.0,
        "background_window": 10.0,
        "pre_roll": 0.75,
        "post_roll": 1.0,
        "min_clip": 2.0,
        "max_clip": 6.0,
        "max_clips_per_hour": 120,
        # Oldest unlabeled clips are deleted first; labeled clips are never deleted.
        "max_disk_mb": 2000,
    },
    "detection": {
        "enabled": True,
        # Seconds between classifier runs while a sound event is active. 0.1 matches training,
        # which scores clips the same way (a run of windows that stays above the threshold).
        "hop": 0.1,
        # Seconds without a hit before the MQTT state returns to OFF.
        "off_delay": 10.0,
        # Hits needed (within off_delay) before the state turns ON.
        "min_hits": 1,
        # Labels with a trained model to load and publish.
        "targets": [KNOCK],
        # Per-target threshold overrides, e.g. {knock: 0.7}. Default: chosen by training.
        "thresholds": {},
        "save_clips": True,  # unused: collection.mode decides (clips with a detection are kept unless "off")
    },
    "mqtt": {
        "enabled": True,
        "host": "localhost",
        "port": 1883,
        "username": None,
        "password": None,
        "topic_prefix": "sound_detector",
        "discovery": True,
        "discovery_prefix": "homeassistant",
    },
    "web": {
        "enabled": True,
        "host": "0.0.0.0",
        "port": 8080,
        # Basic auth for the labeling UI. The clips are recordings of your doorstep:
        # leave a password set unless the UI is unreachable from anything you don't trust.
        "username": "admin",
        "password": None,
        # After the password is entered, the browser stays signed in this long (a cookie),
        # renewed on each visit. Changing the password signs every browser out.
        "session_days": 90,
    },
    "training": {
        # Inverse regularisation strength of the logistic regression. Lower is simpler: 0.01 found
        # 54 of 78 knocks in the fair test at 3 false alarms, against 45 at 1.0 (2026-11-30,
        # 1,050 clips); 1.0 fits each labeled clip too closely to carry over to new ones.
        "C": 0.01,
        # The classifier on top of YAMNet: boosted_trees (a few hundred small decision trees,
        # each correcting the ones before) or logistic (one weighted sum, the C above).
        "model": "boosted_trees",
        "min_positive_clips": 5,
        "min_negative_clips": 10,
        # Judge each whole clip with a second small model, by the rhythm of its hits, once there
        # are 20 clips of the target (see clipcheck.py). On 109 knocks (2026-12-22) it found 90%
        # with half the false alarms, at a threshold of 0.69 instead of 0.28.
        "clip_check": True,
        # The threshold is set so that the model would have raised at most this many false
        # alarms per week, counted on the sounds the detector saved in the last four weeks.
        "false_alarms_per_week": 1.0,
        # A second, looser threshold for a quiet "maybe a knock" heads-up, set the same way
        # with this many more false alarms a week on top of false_alarms_per_week. Published
        # beside the score (maybe_threshold).
        "maybe_per_week": 7.0,
        # Also learn from copies of every clip this many dB quieter, over real background
        # noise, e.g. [-8, -16], so a soft knock sounds familiar. Off by default: on the
        # first real dataset it raised soft knocks and footsteps alike, and found no more.
        "quieter_copies_db": [],
        # Retrain by itself once a week, if clips were labeled since the last training. The new
        # model only replaces the active one if it is better (see train.is_better).
        "auto": False,
        "auto_day": "sunday",
        "auto_hour": 3,
    },
    "categories": DEFAULT_CATEGORIES,
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


# Settings changed in the web UI. They live in the data directory (the service can't write
# /etc) and override the config file, key by key.
SETTINGS_FILE = "settings.yaml"

# What the web UI may change: section -> keys. Secrets are write-only there.
EDITABLE = {
    "source": ["name", "url", "username", "password"],
    "mqtt": ["enabled", "host", "port", "username", "password"],
    "collection": ["mode", "enabled", "debug_min_score", "min_dbfs", "trigger_db", "max_clips_per_hour", "max_disk_mb"],
    "detection": ["targets", "off_delay", "min_hits", "thresholds"],
    "training": ["model", "clip_check", "false_alarms_per_week", "maybe_per_week", "auto", "auto_day", "auto_hour"],
    "web": ["password"],
}
SECRETS = {("source", "password"), ("mqtt", "password"), ("web", "password")}


def _read_yaml(path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def settings_path(cfg: dict) -> Path:
    return Path(cfg["data_dir"]) / SETTINGS_FILE


def load(path: str | os.PathLike | None, with_settings: bool = True) -> dict:
    data = _read_yaml(path) if path else {}
    cfg = _merge(DEFAULTS, data)
    cfg["data_dir"] = str(Path(cfg["data_dir"]).expanduser())
    overrides = settings_path(cfg)
    if with_settings and overrides.exists():
        ui = _read_yaml(overrides)
        cfg = _merge(cfg, {s: {k: v for k, v in (ui.get(s) or {}).items() if k in keys}
                           for s, keys in EDITABLE.items()})
    if not cfg["yamnet_model"]:
        cfg["yamnet_model"] = str(Path(cfg["data_dir"]) / "yamnet.tflite")
    for target in cfg["detection"]["targets"]:
        if not LABEL_RE.match(target):
            raise ValueError(f"invalid target label: {target!r}")
    return cfg


COLLECTION_MODES = ("all", "debug", "off")
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def collection_mode(cfg: dict) -> str:
    coll = cfg["collection"]
    if coll.get("mode") in COLLECTION_MODES:
        return coll["mode"]
    return "all" if coll.get("enabled", True) else "debug"


def valid_label(label: str) -> bool:
    return bool(LABEL_RE.match(label or ""))


def stream_url(source: dict) -> str | None:
    """The source URL with username/password inserted, percent-encoded."""
    from urllib.parse import quote, urlsplit, urlunsplit

    url = source.get("url")
    if not url or not source.get("username"):
        return url
    parts = urlsplit(url)
    if not parts.scheme or "@" in parts.netloc:
        return url  # a file path, or a login already in the URL
    login = quote(str(source["username"]), safe="")
    if source.get("password"):
        login += ":" + quote(str(source["password"]), safe="")
    return urlunsplit(parts._replace(netloc=f"{login}@{parts.netloc}"))


def _coerce(default, value):
    if value is None or value == "":
        return None if default is None or isinstance(default, str) else default
    if isinstance(default, bool):
        if isinstance(value, str):
            return value.lower() in ("1", "true", "yes", "on")
        return bool(value)
    if isinstance(default, int):
        return int(float(value))
    if isinstance(default, float):
        return float(value)
    if isinstance(default, list):
        items = value if isinstance(value, list) else str(value).replace(" ", "").split(",")
        items = [i for i in items if i]
        for item in items:
            if not LABEL_RE.match(item):
                raise ValueError(f"invalid label {item!r}")
        return items
    if isinstance(default, dict):
        if not isinstance(value, dict):
            raise ValueError("expected a mapping")
        out = {}
        for k, v in value.items():
            if not LABEL_RE.match(k):
                raise ValueError(f"invalid label {k!r}")
            if v not in (None, ""):
                out[k] = float(v)
        return out
    return str(value)


def editable_view(cfg: dict) -> dict:
    """The UI-editable settings, with secrets replaced by whether they are set."""
    view = {}
    for section, keys in EDITABLE.items():
        view[section] = {}
        for key in keys:
            value = cfg[section].get(key)
            view[section][key] = {"set": bool(value)} if (section, key) in SECRETS else value
    return view


def save_settings(cfg: dict, changes: dict) -> dict:
    """Validate UI changes and merge them into the settings file. Returns the new file content.

    A secret left empty keeps its current value; send {"clear": true} to remove it.
    """
    path = settings_path(cfg)
    current = _read_yaml(path) if path.exists() else {}
    for section, values in (changes or {}).items():
        if section not in EDITABLE or not isinstance(values, dict):
            raise ValueError(f"not editable: {section}")
        for key, value in values.items():
            if key not in EDITABLE[section]:
                raise ValueError(f"not editable: {section}.{key}")
            if (section, key) in SECRETS:
                if isinstance(value, dict) and value.get("clear"):
                    current.setdefault(section, {})[key] = None
                elif value:
                    current.setdefault(section, {})[key] = str(value)
                continue
            value = _coerce(DEFAULTS[section][key], value)
            if (section, key) == ("collection", "mode") and value not in COLLECTION_MODES:
                raise ValueError(f"collection.mode: one of {', '.join(COLLECTION_MODES)}")
            if (section, key) == ("training", "model") and value not in ("boosted_trees", "logistic"):
                raise ValueError("training.model: boosted_trees or logistic")
            if (section, key) == ("training", "auto_day"):
                value = str(value).lower()
                if value not in WEEKDAYS:
                    raise ValueError(f"training.auto_day: one of {', '.join(WEEKDAYS)}")
            if (section, key) == ("training", "auto_hour") and not 0 <= value <= 23:
                raise ValueError("training.auto_hour: 0 to 23")
            if (section, key) == ("collection", "debug_min_score") and not 0 <= value <= 1:
                raise ValueError("collection.debug_min_score: between 0 and 1")
            current.setdefault(section, {})[key] = value
    if current.get("source", {}).get("name") is not None and not LABEL_RE.match(current["source"]["name"]):
        raise ValueError("source.name: lowercase letters, digits and _ only")
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("# Written by the web UI (Settings). Overrides the config file key by key.\n")
        yaml.safe_dump(current, fh, sort_keys=True)
    tmp.replace(path)
    return current

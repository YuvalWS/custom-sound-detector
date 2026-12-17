"""Weekly automatic training.

Once a week, at the chosen weekday and hour, every detection target whose labels changed since
its last training is retrained. The new model replaces the active one only if it is better
(train.is_better); otherwise it is kept in the Models list with the reason.

What it did last is kept in auto_train.json in the data directory, so a restart neither repeats
a week's check nor forgets that one was missed.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta
from pathlib import Path

from .config import WEEKDAYS

STATE_FILE = "auto_train.json"
_lock = threading.Lock()


def last_slot(now: datetime, weekday: str, hour: int) -> datetime:
    """The most recent time, at or before `now`, that is `hour`:00 on `weekday`."""
    slot = now.replace(hour=hour, minute=0, second=0, microsecond=0)
    slot -= timedelta(days=(now.weekday() - WEEKDAYS.index(weekday)) % 7)
    return slot - timedelta(days=7) if slot > now else slot


def next_slot(now: datetime, weekday: str, hour: int) -> datetime:
    return last_slot(now, weekday, hour) + timedelta(days=7)


def due(now: datetime, last_check: datetime, weekday: str, hour: int) -> bool:
    """A weekly slot has passed since the last check (a missed week is made up for once)."""
    return last_check < last_slot(now, weekday, hour)


def read_state(data_dir) -> dict:
    try:
        return json.loads((Path(data_dir) / STATE_FILE).read_text())
    except (OSError, ValueError):
        return {}


def update_state(data_dir, **changes) -> dict:
    with _lock:
        state = {**read_state(data_dir), **changes}
        path = Path(data_dir) / STATE_FILE
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(path)
        return state

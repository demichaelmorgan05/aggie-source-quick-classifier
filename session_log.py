"""
session_log.py

Two independent responsibilities, both deliberately decoupled from
excel_manager.py and classifier.py:

    1. SessionLogger — appends a permanent, human-readable audit line
       for every change made to the workbook (append-only CSV).
    2. UndoStack — keeps a small in-memory history of recent actions so
       the worker can press U to reverse the last one (or several).

Nothing here talks to Excel or the camera directly. app.py wires the
pieces together and is the only place all three modules meet.
"""

from __future__ import annotations

import csv
import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


LOG_COLUMNS = ["date", "timestamp", "category", "action", "previous_value", "new_value", "source"]


@dataclass
class Action:
    """One reversible action taken during the session."""
    category: str
    action: str            # "+1" / "UNDO"
    previous_value: int
    new_value: int
    source: str            # "AI_CONFIRMED" / "MANUAL" / "UNDO"
    timestamp: datetime.datetime = field(default_factory=datetime.datetime.now)


class SessionLogger:
    """Append-only CSV log of every change made to the workbook this
    session. Never rewrites or truncates an existing log file."""

    def __init__(self, log_path: str = "logs/session_log.csv"):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.log_path.exists():
            with open(self.log_path, newline="") as f:
                header = next(csv.reader(f), None)
            if header != LOG_COLUMNS:
                # Older log without a date column: keep it, start a new one.
                stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                self.log_path.rename(self.log_path.with_name(f"{self.log_path.stem}_old_{stamp}.csv"))
        if not self.log_path.exists():
            with open(self.log_path, "w", newline="") as f:
                csv.writer(f).writerow(LOG_COLUMNS)

    def log(self, action: Action):
        with open(self.log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                action.timestamp.strftime("%Y-%m-%d"),
                action.timestamp.strftime("%H:%M:%S"),
                action.category,
                action.action,
                action.previous_value,
                action.new_value,
                action.source,
            ])


class UndoStack:
    """
    Small in-memory stack of recent actions. Only ADD-type actions
    (not previous undos) are eligible to be undone again, which keeps
    U from ever turning into redo/replay.
    """

    def __init__(self, max_history: int = 20):
        self.max_history = max_history
        self._history: list[Action] = []

    def record(self, action: Action):
        self._history.append(action)
        if len(self._history) > self.max_history:
            self._history.pop(0)

    def can_undo(self) -> bool:
        return len(self._history) > 0

    def pop(self) -> Optional[Action]:
        """Remove and return the most recent undoable action, or None
        if there's nothing left to undo."""
        if not self._history:
            return None
        return self._history.pop()

    def __len__(self):
        return len(self._history)

"""
pantry_controller.py

The business-logic layer between the UI (keyboard/webcam, in app.py) and
the workbook (excel_manager.py). This is what makes "manual mode"
possible: nothing in this file depends on the camera or the classifier
being available or even installed.

app.py should be a thin loop that reads keyboard/webcam input and calls
into PantryController. All the "what actually happens when a category
is confirmed" logic lives here, in one place.
"""

from __future__ import annotations

import datetime
from typing import Optional

from excel_manager import ExcelManager, ExcelManagerError, CATEGORIES
from session_log import Action, SessionLogger, UndoStack


class PantryController:
    def __init__(self, excel_manager: ExcelManager, logger: Optional[SessionLogger] = None,
                 undo_stack: Optional[UndoStack] = None):
        self.excel = excel_manager
        self.logger = logger or SessionLogger()
        self.undo = undo_stack or UndoStack()
        self.last_error: Optional[str] = None

    # ------------------------------------------------------------------

    def today_counts(self) -> dict:
        """Current Quantity Output for all six categories, for today."""
        return self.excel.get_today_output()

    def confirm_category(self, category: str, source: str, for_date: Optional[datetime.date] = None) -> bool:
        """
        Add +1 to `category` for `for_date` (default today) and persist it.
        `source` should be "AI_CONFIRMED" or "MANUAL" for the audit log.

        Returns True on success. On failure, sets self.last_error and
        returns False instead of raising, so the UI loop never crashes
        mid-shift over a spreadsheet hiccup.
        """
        if category not in CATEGORIES:
            self.last_error = f"Unknown category: {category}"
            return False
        try:
            previous_value, new_value = self.excel.increment_category(category, for_date=for_date, source=source)
            self.excel.save_workbook()
        except ExcelManagerError as exc:
            self.last_error = str(exc)
            return False

        action = Action(
            category=category,
            action="+1",
            previous_value=previous_value,
            new_value=new_value,
            source=source,
        )
        self.logger.log(action)
        self.undo.record(action)
        self.last_error = None
        return True

    def undo_last(self) -> Optional[Action]:
        """Reverse the most recent confirmed action. Returns the Action
        that was undone (with its post-undo values), or None if there
        was nothing to undo."""
        action = self.undo.pop()
        if action is None:
            self.last_error = "Nothing to undo."
            return None

        try:
            _, reverted_value = self.excel.decrement_category(
                action.category, for_date=action.timestamp.date())
            self.excel.save_workbook()
        except ExcelManagerError as exc:
            self.last_error = str(exc)
            # Put it back on the stack — the undo didn't actually happen.
            self.undo.record(action)
            return None

        undo_action = Action(
            category=action.category,
            action="UNDO",
            previous_value=action.new_value,
            new_value=reverted_value,
            source="UNDO",
        )
        self.logger.log(undo_action)
        self.last_error = None
        return undo_action


if __name__ == "__main__":
    # Manual-mode-only smoke test: no camera, no classifier, just the
    # keyboard-shortcut logic path (1-6 = category, U = undo).
    import tempfile
    from pathlib import Path
    tmp = Path(tempfile.mkdtemp())
    mgr = ExcelManager(str(tmp / "smoke.xlsx"), make_backup=False)
    mgr.load()
    controller = PantryController(mgr, logger=SessionLogger(str(tmp / "log.csv")))

    print("Before:", controller.today_counts())
    controller.confirm_category("Snacks", source="MANUAL")
    print("After +1 Snacks:", controller.today_counts())
    controller.undo_last()
    print("After undo:", controller.today_counts())

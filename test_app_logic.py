"""
test_app_logic.py

Exercises PantryApp.handle_key() directly — no cv2 window, no real
camera needed (WebcamClassifierFeed.start() will just fail to open a
camera in this sandbox and fall back to manual_mode, which is exactly
the code path we want to confirm works).

Run: python3 test_app_logic.py
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np

import app as app_module
from session_log import SessionLogger

# Tests use a throwaway workbook and activity log in a temp folder, so
# running them never touches the real pantry_counts.xlsx or the real
# logs/session_log.csv that the Activity Log screen shows.
TMP = Path(tempfile.mkdtemp(prefix="pantry_test_"))
WORKBOOK = str(TMP / "test_pantry_counts.xlsx")
_RealPantryApp = app_module.PantryApp
KEY_ENTER, KEY_U, KEY_R, KEY_TO_CATEGORY = (app_module.KEY_ENTER, app_module.KEY_U,
                                             app_module.KEY_R, app_module.KEY_TO_CATEGORY)


def PantryApp(*args, **kwargs):
    a = _RealPantryApp(*args, **kwargs)
    a.excel.make_backup = False
    a.controller.logger = SessionLogger(str(TMP / "test_session_log.csv"))
    return a


def fresh_workbook():
    """Start each test from an empty workbook (a brand-new day)."""
    Path(WORKBOOK).unlink(missing_ok=True)


def test_manual_mode_increments_and_undo():
    fresh_workbook()
    app = PantryApp(WORKBOOK, camera_index=99, save_corrections=False, classifier_backend="mock")  # bogus index -> manual mode
    assert app.manual_mode is True, "Expected manual mode with no camera available"

    before = app.controller.today_counts()
    key = next(iter(KEY_ENTER))
    result = app.handle_key(list(KEY_TO_CATEGORY.keys())[3], current_prediction=None, current_frame=None)
    assert result == "CONFIRM_MANUAL", result

    after = app.controller.today_counts()
    assert after["Snacks"] == before["Snacks"] + 1, (before, after)

    undo_result = app.handle_key(next(iter(KEY_U)), current_prediction=None, current_frame=None)
    assert undo_result == "UNDO", undo_result
    restored = app.controller.today_counts()
    assert restored == before, (before, restored)

    print("test_manual_mode_increments_and_undo: PASS")


def test_enter_requires_prediction():
    fresh_workbook()
    app = PantryApp(WORKBOOK, camera_index=99, save_corrections=False, classifier_backend="mock")
    result = app.handle_key(next(iter(KEY_ENTER)), current_prediction=None, current_frame=None)
    assert result == "NO_PREDICTION", result
    print("test_enter_requires_prediction: PASS")


def test_enter_accepts_ai_prediction():
    fresh_workbook()
    app = PantryApp(WORKBOOK, camera_index=99, save_corrections=False, classifier_backend="mock")
    before = app.controller.today_counts()
    prediction = {"category": "Hygiene", "confidence": 0.91}
    result = app.handle_key(next(iter(KEY_ENTER)), current_prediction=prediction, current_frame=None)
    assert result == "CONFIRM_AI", result
    after = app.controller.today_counts()
    assert after["Hygiene"] == before["Hygiene"] + 1, (before, after)
    print("test_enter_accepts_ai_prediction: PASS")


def test_manual_override_saves_correction():
    fresh_workbook()
    # Save into a temp folder, not the real data/corrections: CLIP uses
    # that folder as reference photos, so a blank test frame there would
    # teach it that black squares are Grains and Pasta.
    import tempfile
    from pathlib import Path
    import corrections
    tmp_root = Path(tempfile.mkdtemp())
    original_root = corrections.CORRECTIONS_ROOT
    corrections.CORRECTIONS_ROOT = tmp_root
    try:
        app = PantryApp(WORKBOOK, camera_index=99, save_corrections=True, classifier_backend="mock")
        fake_frame = np.zeros((100, 100, 3), dtype="uint8")
        prediction = {"category": "Snacks", "confidence": 0.72}  # AI says Snacks
        override_key = [k for k, v in KEY_TO_CATEGORY.items() if v == "Grains and Pasta"][0]

        result = app.handle_key(override_key, current_prediction=prediction, current_frame=fake_frame)
        assert result == "CONFIRM_MANUAL", result

        import time
        time.sleep(0.3)  # let the background save thread finish
        saved = list((tmp_root / "grains_and_pasta").glob("*.jpg"))
        assert len(saved) >= 1, "Expected a correction image to be saved"
    finally:
        corrections.CORRECTIONS_ROOT = original_root
        shutil.rmtree(tmp_root, ignore_errors=True)
    print("test_manual_override_saves_correction: PASS")


def test_rescan_clears_prediction_without_writing():
    fresh_workbook()
    app = PantryApp(WORKBOOK, camera_index=99, save_corrections=False, classifier_backend="mock")
    before = app.controller.today_counts()
    result = app.handle_key(next(iter(KEY_R)), current_prediction={"category": "Canned Goods", "confidence": 0.9},
                             current_frame=None)
    assert result == "RESCAN", result
    after = app.controller.today_counts()
    assert after == before, "Rescan must never change the spreadsheet"
    print("test_rescan_clears_prediction_without_writing: PASS")


if __name__ == "__main__":
    test_manual_mode_increments_and_undo()
    test_enter_requires_prediction()
    test_enter_accepts_ai_prediction()
    test_manual_override_saves_correction()
    test_rescan_clears_prediction_without_writing()
    shutil.rmtree(TMP, ignore_errors=True)
    print("\nAll app-logic tests passed.")

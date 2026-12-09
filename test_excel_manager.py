"""
test_excel_manager.py

Checks the daily-sheet workbook: each day starts fresh, earlier days are
kept, undo marks rows instead of deleting them, the Summary sheet adds up,
and a workbook locked by Excel gives a clear error instead of a crash.

Run: python test_excel_manager.py   (uses a temp folder, never the real file)
"""

import datetime
import shutil
import tempfile
from pathlib import Path

from openpyxl import load_workbook

import excel_manager as em
from excel_manager import CATEGORIES, ExcelManager, ExcelManagerError

TMP = Path(tempfile.mkdtemp(prefix="pantry_xl_test_"))
TODAY = datetime.date.today()
YESTERDAY = TODAY - datetime.timedelta(days=1)


def new_manager(name):
    return ExcelManager(str(TMP / name), make_backup=False).load()


def test_new_day_starts_at_zero():
    mgr = new_manager("a.xlsx")
    assert mgr.get_today_output() == {c: 0 for c in CATEGORIES}
    mgr.increment_category("Snacks", for_date=YESTERDAY)
    mgr.increment_category("Snacks", for_date=YESTERDAY)
    mgr.save_workbook()
    # Yesterday's items don't leak into today.
    assert mgr.get_today_output()["Snacks"] == 0
    assert mgr.get_today_output(YESTERDAY)["Snacks"] == 2
    print("test_new_day_starts_at_zero: PASS")


def test_sheets_summary_and_order():
    mgr = new_manager("b.xlsx")
    mgr.increment_category("Hygiene", for_date=YESTERDAY, source="MANUAL")
    mgr.increment_category("Canned Goods", source="AI_CONFIRMED")
    mgr.increment_category("Canned Goods", source="MANUAL")
    mgr.save_workbook()

    wb = load_workbook(TMP / "b.xlsx")
    assert wb.sheetnames == ["Summary", em.sheet_name_for(TODAY), em.sheet_name_for(YESTERDAY)], wb.sheetnames

    day = wb[em.sheet_name_for(TODAY)]
    assert day.freeze_panes == "A5"
    assert [day.cell(em.DAY_HEADER_ROW, c).value for c in range(1, 7)] == em.DAY_HEADERS
    first = em.DAY_FIRST_ROW
    assert day.cell(first, em.COL_CATEGORY).value == "Canned Goods"
    assert day.cell(first, em.COL_HOW).value == "AI guess, confirmed"
    assert day.cell(first, em.COL_TIME).number_format == em.TIME_FORMAT
    assert day.cell(first, em.COL_DATE).number_format == em.DATE_FORMAT

    s = wb["Summary"]
    header = [s.cell(em.SUM_HEADER_ROW, c).value for c in range(1, em.SUM_TOTAL_COL + 1)]
    assert header == ["Date"] + CATEGORIES + ["Total"], header
    all_days = [s.cell(em.SUM_ALL_DAYS_ROW, c).value for c in range(1, em.SUM_TOTAL_COL + 1)]
    assert all_days[0] == "All days" and all_days[-1] == 3, all_days
    newest = s.cell(em.SUM_FIRST_DAY_ROW, 1).value
    assert newest.date() == TODAY, newest
    assert s.cell(em.SUM_FIRST_DAY_ROW, em.SUM_TOTAL_COL).value == 2
    assert s.cell(em.SUM_FIRST_DAY_ROW + 1, em.SUM_TOTAL_COL).value == 1
    print("test_sheets_summary_and_order: PASS")


def test_undo_marks_row_and_survives_reload():
    mgr = new_manager("c.xlsx")
    mgr.increment_category("Snacks")
    mgr.increment_category("Grains and Pasta")
    mgr.increment_category("Snacks")
    assert mgr.decrement_category("Snacks") == (2, 1)
    mgr.save_workbook()

    again = new_manager("c.xlsx")
    assert again.get_today_output()["Snacks"] == 1
    statuses = [e["status"] for e in again.get_day_entries()]
    assert statuses == ["Logged", "Logged", "Undone"], statuses  # newest Snacks row undone
    again.decrement_category("Snacks")
    try:
        again.decrement_category("Snacks")
        raise AssertionError("expected refusal below zero")
    except ExcelManagerError:
        pass
    print("test_undo_marks_row_and_survives_reload: PASS")


def test_locked_file_gives_clear_error():
    mgr = new_manager("d.xlsx")
    mgr.increment_category("Snacks")
    mgr.save_workbook()

    original = em.os.replace

    def locked(*_a, **_k):
        raise PermissionError("file in use")
    em.os.replace = locked
    try:
        mgr.increment_category("Snacks")
        mgr.save_workbook()
        raise AssertionError("expected an ExcelManagerError")
    except ExcelManagerError as exc:
        assert "Excel" in str(exc)
    finally:
        em.os.replace = original
    assert not (TMP / "d.tmp.xlsx").exists(), "temp file should be cleaned up"
    print("test_locked_file_gives_clear_error: PASS")


if __name__ == "__main__":
    try:
        test_new_day_starts_at_zero()
        test_sheets_summary_and_order()
        test_undo_marks_row_and_survives_reload()
        test_locked_file_gives_clear_error()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("\nAll spreadsheet tests passed.")

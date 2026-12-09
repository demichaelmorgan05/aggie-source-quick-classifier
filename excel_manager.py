"""
excel_manager.py

The ONLY module in this project that touches the Excel workbook.

Everything else (classifier, webcam, keyboard controls, undo, UI) is kept
separate from this on purpose: manual mode and undo must keep working
even if the machine-learning parts of the system are broken or absent.

Workbook layout (created automatically if the file doesn't exist):

    Summary       One row per day, newest at the top: Date, one column
                  per category, Total. An "All days" row sits above the
                  daily rows. Rebuilt from the day sheets on every save.

    12-01-2026    One sheet per day, named MM-DD-YYYY, newest tab first.
    11-30-2026    Each starts empty. Every item logged that day is one
    ...           row: #, Date, Time, Category, Status, How logged.
                  Undo doesn't delete the row; it marks it "Undone"
                  (grey, struck through) so the day keeps an honest
                  record. A small "Day Totals" table sits on the right.

So each day has its own fresh data, and earlier days are kept.

Design rules:
    - Counts always come from the item rows (status "Logged"), never
      from a typed-in number, so the totals can't drift from the log.
    - Saves go to a temp file first and only replace the real file once
      the save worked, so a crash can't leave a half-written workbook.
    - If Excel has the file open (Windows locks it), the save fails with
      a plain-English ExcelManagerError instead of crashing the app.
"""

from __future__ import annotations

import datetime
import os
import shutil
from pathlib import Path
from typing import Optional

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.hyperlink import Hyperlink
from openpyxl.worksheet.worksheet import Worksheet

CATEGORIES = [
    "Canned Goods",
    "Condiments and Sauce",
    "Grains and Pasta",
    "Snacks",
    "Hygiene",
    "Baking Mixes",
]

PANTRY_NAME = "Aggie Source Rack & Food Pantry"
SUMMARY_SHEET = "Summary"
SHEET_DATE_FORMAT = "%m-%d-%Y"   # day sheet names, e.g. 12-01-2026

STATUS_LOGGED = "Logged"
STATUS_UNDONE = "Undone"
HOW_LOGGED = {
    "AI_CONFIRMED": "AI guess, confirmed",
    "MANUAL": "Number key",
}

# ---- Day sheet layout ----
DAY_HEADER_ROW = 4
DAY_FIRST_ROW = DAY_HEADER_ROW + 1
COL_NUM, COL_DATE, COL_TIME, COL_CATEGORY, COL_STATUS, COL_HOW = 1, 2, 3, 4, 5, 6
DAY_HEADERS = ["#", "Date", "Time", "Category", "Status", "How logged"]
DAY_WIDTHS = {"A": 6, "B": 13, "C": 13, "D": 24, "E": 11, "F": 21, "G": 3, "H": 24, "I": 10}
TOTALS_LABEL_COL, TOTALS_VALUE_COL = 8, 9   # H, I

# ---- Summary sheet layout ----
SUM_HEADER_ROW = 4
SUM_ALL_DAYS_ROW = 5
SUM_FIRST_DAY_ROW = 6
SUM_TOTAL_COL = 2 + len(CATEGORIES)   # H

# ---- Look (Aggie Source blue and gold, same as the Pantry Home header) ----
BLUE = "0B3F7E"
GOLD = "F6C141"
PALE_BLUE = "EEF3FA"
GREY_TEXT = "8A94A0"
LINE = "C9D3E0"

TITLE_FILL = PatternFill("solid", start_color=BLUE, end_color=BLUE)
SUBTITLE_FILL = PatternFill("solid", start_color=GOLD, end_color=GOLD)
HEADER_FILL = PatternFill("solid", start_color=BLUE, end_color=BLUE)
STRIPE_FILL = PatternFill("solid", start_color=PALE_BLUE, end_color=PALE_BLUE)
TOTAL_FILL = PatternFill("solid", start_color=GOLD, end_color=GOLD)
NO_FILL = PatternFill(fill_type=None)

TITLE_FONT = Font(name="Calibri", size=15, bold=True, color="FFFFFF")
SUBTITLE_FONT = Font(name="Calibri", size=11, bold=True, color=BLUE)
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
BODY_FONT = Font(name="Calibri", size=11, color="1F2A24")
BOLD_FONT = Font(name="Calibri", size=11, bold=True, color=BLUE)
UNDONE_FONT = Font(name="Calibri", size=11, color=GREY_TEXT, strike=True)
UNDONE_STATUS_FONT = Font(name="Calibri", size=11, color=GREY_TEXT, italic=True)
NOTE_FONT = Font(name="Calibri", size=9, italic=True, color=GREY_TEXT)

THIN = Side(style="thin", color=LINE)
CELL_BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
CENTER = Alignment(horizontal="center", vertical="center")
LEFT = Alignment(horizontal="left", vertical="center")

DATE_FORMAT = "m/d/yyyy"
TIME_FORMAT = "h:mm:ss AM/PM"
SUMMARY_DATE_FORMAT = "ddd m/d/yyyy"


class ExcelManagerError(Exception):
    """Raised for anything that would risk corrupting the workbook, or
    when the workbook can't be read or written (e.g. open in Excel)."""


def sheet_name_for(day: datetime.date) -> str:
    return day.strftime(SHEET_DATE_FORMAT)


def date_from_sheet_name(name: str) -> Optional[datetime.date]:
    try:
        return datetime.datetime.strptime(name, SHEET_DATE_FORMAT).date()
    except ValueError:
        return None


class ExcelManager:
    """
    Usage:
        mgr = ExcelManager("pantry_counts.xlsx")
        mgr.load()                       # creates the file if missing
        mgr.increment_category("Snacks", source="MANUAL")
        mgr.save_workbook()
        mgr.get_today_output()           # {"Canned Goods": 0, "Snacks": 1, ...}
    """

    def __init__(self, workbook_path: str, make_backup: bool = True):
        self.workbook_path = Path(workbook_path)
        self.make_backup = make_backup
        self.wb: Optional[Workbook] = None
        self._counts_cache: dict[datetime.date, dict[str, int]] = {}
        self._backed_up_on: Optional[datetime.date] = None

    # ------------------------------------------------------------------
    # Loading / saving
    # ------------------------------------------------------------------

    def load(self):
        """Open the workbook, or start a new one (Summary sheet only) if
        the file doesn't exist yet. The new file is written on the first
        save."""
        self._counts_cache.clear()
        if not self.workbook_path.exists():
            self.wb = Workbook()
            ws = self.wb.active
            ws.title = SUMMARY_SHEET
            self._rebuild_summary()
            return self
        try:
            self.wb = load_workbook(self.workbook_path)
        except Exception as exc:  # openpyxl raises several exception types
            raise ExcelManagerError(f"Could not open the spreadsheet: {exc}") from exc
        if SUMMARY_SHEET not in self.wb.sheetnames:
            self.wb.create_sheet(SUMMARY_SHEET, 0)
            self._rebuild_summary()
        return self

    def _ensure_loaded(self):
        if self.wb is None:
            raise ExcelManagerError("Workbook not loaded. Call load() first.")

    def save_workbook(self):
        """Rebuild the Summary sheet, then save safely (temp file first)."""
        self._ensure_loaded()
        self._rebuild_summary()

        if self.make_backup:
            self._write_backup()

        self.workbook_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.workbook_path.with_suffix(".tmp.xlsx")
        try:
            self.wb.save(tmp_path)
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            raise ExcelManagerError(f"Save failed, spreadsheet left untouched: {exc}") from exc

        try:
            os.replace(tmp_path, self.workbook_path)
        except PermissionError as exc:
            tmp_path.unlink(missing_ok=True)
            # Windows locks a workbook while Excel has it open. Kept short
            # because the scanner shows it in a banner on the camera view.
            raise ExcelManagerError("Close the spreadsheet in Excel, then retry") from exc

    def _write_backup(self):
        """One backup per day (before the first save of the day), in
        backups/, so there's always a copy from before today's changes."""
        today = datetime.date.today()
        if self._backed_up_on == today or not self.workbook_path.exists():
            return
        backup_dir = self.workbook_path.parent / "backups"
        backup_dir.mkdir(exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = backup_dir / f"{self.workbook_path.stem}_{stamp}.xlsx"
        try:
            shutil.copy2(self.workbook_path, backup_path)
            self._backed_up_on = today
        except Exception:
            pass  # backups are best-effort; never block a real save

    # ------------------------------------------------------------------
    # Day sheets
    # ------------------------------------------------------------------

    def day_sheet(self, day: datetime.date, create: bool = False) -> Optional[Worksheet]:
        self._ensure_loaded()
        name = sheet_name_for(day)
        if name in self.wb.sheetnames:
            return self.wb[name]
        if not create:
            return None
        return self._create_day_sheet(day)

    def day_sheet_dates(self) -> list[datetime.date]:
        """Dates that have a sheet, newest first."""
        self._ensure_loaded()
        dates = [d for d in map(date_from_sheet_name, self.wb.sheetnames) if d]
        return sorted(dates, reverse=True)

    def _create_day_sheet(self, day: datetime.date) -> Worksheet:
        # Keep tabs in order: Summary, then newest day first.
        newer = [d for d in self.day_sheet_dates() if d > day]
        index = self.wb.sheetnames.index(sheet_name_for(newer[-1])) + 1 if newer else 1
        ws = self.wb.create_sheet(sheet_name_for(day), index)
        ws.sheet_properties.tabColor = GOLD if day == datetime.date.today() else BLUE

        for col, width in DAY_WIDTHS.items():
            ws.column_dimensions[col].width = width

        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=TOTALS_VALUE_COL)
        ws.cell(1, 1, PANTRY_NAME)
        ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=TOTALS_VALUE_COL)
        ws.cell(2, 1, f"Items logged on {day.strftime('%A, %B')} {day.day}, {day.year}")
        for col in range(1, TOTALS_VALUE_COL + 1):
            ws.cell(1, col).fill = TITLE_FILL
            ws.cell(2, col).fill = SUBTITLE_FILL
        ws.cell(1, 1).font = TITLE_FONT
        ws.cell(1, 1).alignment = LEFT
        ws.cell(2, 1).font = SUBTITLE_FONT
        ws.cell(2, 1).alignment = LEFT
        ws.row_dimensions[1].height = 26
        ws.row_dimensions[2].height = 18
        ws.cell(3, 1, "One row per item. Undone items stay listed but don't count.").font = NOTE_FONT

        for col, title in enumerate(DAY_HEADERS, start=1):
            self._header_cell(ws.cell(DAY_HEADER_ROW, col, title))
        self._header_cell(ws.cell(DAY_HEADER_ROW, TOTALS_LABEL_COL, "Day Totals"))
        self._header_cell(ws.cell(DAY_HEADER_ROW, TOTALS_VALUE_COL, "Items"))
        ws.row_dimensions[DAY_HEADER_ROW].height = 20
        ws.freeze_panes = ws.cell(DAY_FIRST_ROW, 1)
        ws.print_title_rows = f"{DAY_HEADER_ROW}:{DAY_HEADER_ROW}"
        ws.page_setup.orientation = "portrait"
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0
        ws.sheet_properties.pageSetUpPr.fitToPage = True

        self._counts_cache[day] = {c: 0 for c in CATEGORIES}
        self._write_day_totals(ws, day)
        return ws

    def _header_cell(self, cell):
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = CENTER
        cell.border = CELL_BORDER

    def _item_rows(self, ws: Worksheet):
        """Yield (row_number, category, status) for every item row."""
        row = DAY_FIRST_ROW
        while True:
            cat = ws.cell(row, COL_CATEGORY).value
            if cat is None:
                return
            yield row, cat, ws.cell(row, COL_STATUS).value
            row += 1

    def _count_day(self, day: datetime.date) -> dict[str, int]:
        if day in self._counts_cache:
            return self._counts_cache[day]
        counts = {c: 0 for c in CATEGORIES}
        ws = self.day_sheet(day)
        if ws is not None:
            for _, cat, status in self._item_rows(ws):
                if status == STATUS_LOGGED and cat in counts:
                    counts[cat] += 1
        self._counts_cache[day] = counts
        return counts

    def _write_day_totals(self, ws: Worksheet, day: datetime.date):
        counts = self._count_day(day)
        for i, cat in enumerate(CATEGORIES):
            r = DAY_FIRST_ROW + i
            label = ws.cell(r, TOTALS_LABEL_COL, cat)
            value = ws.cell(r, TOTALS_VALUE_COL, counts[cat])
            for c in (label, value):
                c.font = BODY_FONT
                c.border = CELL_BORDER
                c.fill = STRIPE_FILL if i % 2 else NO_FILL
            value.alignment = CENTER
        r = DAY_FIRST_ROW + len(CATEGORIES)
        label = ws.cell(r, TOTALS_LABEL_COL, "Total")
        value = ws.cell(r, TOTALS_VALUE_COL, sum(counts.values()))
        for c in (label, value):
            c.font = BOLD_FONT
            c.fill = TOTAL_FILL
            c.border = CELL_BORDER
        value.alignment = CENTER

    def _style_item_row(self, ws: Worksheet, row: int):
        undone = ws.cell(row, COL_STATUS).value == STATUS_UNDONE
        stripe = STRIPE_FILL if (row - DAY_FIRST_ROW) % 2 else NO_FILL
        for col in range(1, len(DAY_HEADERS) + 1):
            c = ws.cell(row, col)
            c.border = CELL_BORDER
            c.fill = stripe
            c.font = UNDONE_FONT if undone else BODY_FONT
            c.alignment = CENTER if col in (COL_NUM, COL_DATE, COL_TIME, COL_STATUS) else LEFT
        if undone:
            ws.cell(row, COL_STATUS).font = UNDONE_STATUS_FONT
        ws.cell(row, COL_DATE).number_format = DATE_FORMAT
        ws.cell(row, COL_TIME).number_format = TIME_FORMAT

    def get_day_entries(self, day: Optional[datetime.date] = None) -> list[dict]:
        """Every item row for a day, oldest first, as plain dicts."""
        self._ensure_loaded()
        day = day or datetime.date.today()
        ws = self.day_sheet(day)
        if ws is None:
            return []
        entries = []
        for row, cat, status in self._item_rows(ws):
            t = ws.cell(row, COL_TIME).value
            entries.append({
                "number": ws.cell(row, COL_NUM).value,
                "date": day,
                "time": t,
                "category": cat,
                "status": status,
                "how": ws.cell(row, COL_HOW).value,
            })
        return entries

    # ------------------------------------------------------------------
    # Reading / writing counts
    # ------------------------------------------------------------------

    def get_today_output(self, for_date: Optional[datetime.date] = None) -> dict:
        """{category: items logged} for the given day (default today).
        A day with no sheet yet is all zeros: every day starts fresh."""
        self._ensure_loaded()
        return dict(self._count_day(for_date or datetime.date.today()))

    def increment_category(
        self, category: str, for_date: Optional[datetime.date] = None, amount: int = 1,
        source: str = "MANUAL", at: Optional[datetime.time] = None,
    ) -> tuple[int, int]:
        """Log `amount` items of `category` (one row each) on the day's
        sheet, creating the sheet if it's the first item of the day.
        Returns (previous_count, new_count). Call save_workbook() after."""
        self._ensure_loaded()
        if category not in CATEGORIES:
            raise ExcelManagerError(f"Unknown category: {category!r}")
        if amount < 1:
            raise ExcelManagerError("amount must be at least 1")
        day = for_date or datetime.date.today()
        ws = self.day_sheet(day, create=True)
        counts = self._count_day(day)
        previous = counts[category]

        rows = list(self._item_rows(ws))
        next_row = rows[-1][0] + 1 if rows else DAY_FIRST_ROW
        clock = at or datetime.datetime.now().time()
        for i in range(amount):
            r = next_row + i
            ws.cell(r, COL_NUM, r - DAY_FIRST_ROW + 1)
            ws.cell(r, COL_DATE, day)
            ws.cell(r, COL_TIME, clock.replace(microsecond=0))
            ws.cell(r, COL_CATEGORY, category)
            ws.cell(r, COL_STATUS, STATUS_LOGGED)
            ws.cell(r, COL_HOW, HOW_LOGGED.get(source, source))
            self._style_item_row(ws, r)

        counts[category] = previous + amount
        self._write_day_totals(ws, day)
        return previous, counts[category]

    def decrement_category(
        self, category: str, for_date: Optional[datetime.date] = None, amount: int = 1
    ) -> tuple[int, int]:
        """Undo: mark the most recent still-counted `category` item(s) of
        the day as "Undone". Returns (previous_count, new_count)."""
        self._ensure_loaded()
        if category not in CATEGORIES:
            raise ExcelManagerError(f"Unknown category: {category!r}")
        day = for_date or datetime.date.today()
        ws = self.day_sheet(day)
        counts = self._count_day(day)
        previous = counts[category]
        if ws is None or previous < amount:
            raise ExcelManagerError(
                f"Refusing to set '{category}' below zero for {day:%m/%d/%Y}."
            )
        logged = [r for r, cat, status in self._item_rows(ws)
                  if cat == category and status == STATUS_LOGGED]
        for r in logged[-amount:]:
            ws.cell(r, COL_STATUS, STATUS_UNDONE)
            self._style_item_row(ws, r)
        counts[category] = previous - amount
        self._write_day_totals(ws, day)
        return previous, counts[category]

    # ------------------------------------------------------------------
    # Summary sheet
    # ------------------------------------------------------------------

    def _rebuild_summary(self):
        ws = self.wb[SUMMARY_SHEET]
        if self.wb.sheetnames[0] != SUMMARY_SHEET:
            self.wb.move_sheet(ws, offset=-self.wb.sheetnames.index(SUMMARY_SHEET))
        ws.sheet_properties.tabColor = BLUE
        # Clear the old table (values and styles) before redrawing it.
        for merged in list(ws.merged_cells.ranges):
            ws.unmerge_cells(str(merged))
        if ws.max_row >= 1:
            ws.delete_rows(1, ws.max_row)

        last_col = SUM_TOTAL_COL
        ws.column_dimensions["A"].width = 17
        for i in range(len(CATEGORIES)):
            ws.column_dimensions[chr(ord("B") + i)].width = 15
        ws.column_dimensions[chr(ord("A") + last_col - 1)].width = 11

        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=last_col)
        ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=last_col)
        ws.cell(1, 1, f"{PANTRY_NAME}: Daily Totals")
        ws.cell(2, 1, "Items given out per day, newest day first. "
                      "Each day's tab lists every item logged.")
        for col in range(1, last_col + 1):
            ws.cell(1, col).fill = TITLE_FILL
            ws.cell(2, col).fill = SUBTITLE_FILL
        ws.cell(1, 1).font = TITLE_FONT
        ws.cell(2, 1).font = SUBTITLE_FONT
        ws.cell(1, 1).alignment = LEFT
        ws.cell(2, 1).alignment = LEFT
        ws.row_dimensions[1].height = 26
        ws.row_dimensions[2].height = 18
        ws.cell(3, 1, f"Updated automatically by the scanner. Last update "
                      f"{datetime.datetime.now():%m/%d/%Y %I:%M %p}.").font = NOTE_FONT

        headers = ["Date"] + CATEGORIES + ["Total"]
        for col, title in enumerate(headers, start=1):
            c = ws.cell(SUM_HEADER_ROW, col, title)
            self._header_cell(c)
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.row_dimensions[SUM_HEADER_ROW].height = 32

        days = self.day_sheet_dates()
        per_day = [(d, self._count_day(d)) for d in days]
        all_days = {c: sum(counts[c] for _, counts in per_day) for c in CATEGORIES}

        def write_row(r, first, counts, font, fill):
            ws.cell(r, 1, first)
            for i, cat in enumerate(CATEGORIES, start=2):
                ws.cell(r, i, counts[cat])
            ws.cell(r, last_col, sum(counts.values()))
            for col in range(1, last_col + 1):
                c = ws.cell(r, col)
                c.font = font
                c.fill = fill
                c.border = CELL_BORDER
                c.alignment = CENTER
            ws.cell(r, last_col).font = Font(name="Calibri", size=11, bold=True, color=BLUE)

        write_row(SUM_ALL_DAYS_ROW, "All days", all_days, BOLD_FONT, TOTAL_FILL)
        for i, (d, counts) in enumerate(per_day):
            r = SUM_FIRST_DAY_ROW + i
            write_row(r, d, counts, BODY_FONT, STRIPE_FILL if i % 2 else NO_FILL)
            ws.cell(r, 1).number_format = SUMMARY_DATE_FORMAT
            link = ws.cell(r, 1)
            link.hyperlink = Hyperlink(ref=link.coordinate, location=f"'{sheet_name_for(d)}'!A1",
                                       tooltip="Open this day's list of items")
            link.font = Font(name="Calibri", size=11, color="2F6FB3", underline="single")
        if not per_day:
            ws.cell(SUM_FIRST_DAY_ROW, 1, "No items logged yet.").font = NOTE_FONT

        ws.freeze_panes = ws.cell(SUM_FIRST_DAY_ROW, 2)
        ws.print_title_rows = f"{SUM_HEADER_ROW}:{SUM_HEADER_ROW}"
        ws.page_setup.orientation = "landscape"
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0
        ws.sheet_properties.pageSetUpPr.fitToPage = True

        # Only today's tab is gold, so older days go back to blue.
        today = datetime.date.today()
        for d in days:
            self.wb[sheet_name_for(d)].sheet_properties.tabColor = GOLD if d == today else BLUE
        self.wb.active = 0


if __name__ == "__main__":
    # Smoke test against a throwaway workbook (never the real one).
    import tempfile
    path = Path(tempfile.mkdtemp()) / "smoke.xlsx"
    mgr = ExcelManager(str(path), make_backup=False).load()
    print("Before:", mgr.get_today_output())
    mgr.increment_category("Canned Goods", source="AI_CONFIRMED")
    mgr.save_workbook()
    print("After reload:", ExcelManager(str(path)).load().get_today_output())
    print("Saved to", path)

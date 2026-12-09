"""
create_sample_workbook.py

Builds a DEMO workbook (demo_pantry_counts.xlsx) with a few days of
made-up counts, in exactly the format the scanner writes, so the layout
can be shown in a presentation without touching the real
pantry_counts.xlsx.

Run: python create_sample_workbook.py
"""

import datetime
import random
from pathlib import Path

from excel_manager import CATEGORIES, ExcelManager

OUT = Path(__file__).resolve().parent / "demo_pantry_counts.xlsx"


def main(out_path: Path = OUT, days: int = 5, seed: int = 7):
    out_path = Path(out_path)
    out_path.unlink(missing_ok=True)
    rng = random.Random(seed)
    mgr = ExcelManager(str(out_path), make_backup=False).load()
    today = datetime.date.today()
    for back in range(days, 0, -1):   # past days only; today starts fresh
        day = today - datetime.timedelta(days=back)
        items = [cat for cat in CATEGORIES for _ in range(rng.randint(0, 9))]
        rng.shuffle(items)
        # Spread the items across an 11 AM - 3 PM shift.
        minutes = sorted(rng.sample(range(0, 240 * 60), len(items)))
        for cat, sec in zip(items, minutes):
            at = (datetime.datetime.combine(day, datetime.time(11)) + datetime.timedelta(seconds=sec)).time()
            mgr.increment_category(cat, for_date=day, at=at,
                                   source=rng.choices(["AI_CONFIRMED", "MANUAL"], [3, 1])[0])
        if items:
            mgr.decrement_category(items[-1], for_date=day)   # show what an undo looks like
    mgr.save_workbook()
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

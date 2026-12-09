"""
corrections.py

When a worker overrides the AI's prediction with a manual category key,
that's free training signal: save the frame under
data/corrections/<predicted-wrong-class>/ ... actually under the
CORRECT class folder, so a future training run can treat
data/corrections/<class>/ as more labeled examples of <class>.

Saving happens on a background thread so it never adds latency to the
"press the correct number key" workflow.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional

import cv2

from classifier import DISPLAY_TO_CLASS

CORRECTIONS_ROOT = Path("data/corrections")


def save_correction_async(frame, correct_category: str, predicted_category: Optional[str] = None):
    """Fire-and-forget save of `frame` into
    data/corrections/<correct_category_folder>/. Safe to call from the
    main UI thread — the actual disk write happens on a daemon thread."""
    if frame is None:
        return
    class_folder = DISPLAY_TO_CLASS.get(correct_category)
    if class_folder is None:
        return  # unknown category label; nothing safe to do

    def _write():
        out_dir = CORRECTIONS_ROOT / class_folder
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        wrong_tag = f"_was_{DISPLAY_TO_CLASS.get(predicted_category, 'unknown')}" if predicted_category else ""
        filename = out_dir / f"{stamp}{wrong_tag}_{int(time.time() * 1000) % 1000:03d}.jpg"
        try:
            cv2.imwrite(str(filename), frame)
        except Exception:
            # Correction capture is a nice-to-have; never let a disk or
            # codec issue affect the live workflow.
            pass

    threading.Thread(target=_write, daemon=True).start()

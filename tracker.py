"""
tracker.py

Phase 4, kept deliberately optional.

MediaPipe Hands already does its own frame-to-frame tracking internally
(that's what `static_image_mode=False` buys you), and roi_selector.py
smooths and holds the box. For this workflow that has been enough, so
the default pipeline uses NO extra tracker — per the spec's "if hand
tracking alone is stable enough, avoid adding unnecessary complexity".

This module exists for the case where you add YOLO (Option B) and don't
want to run the detector on every frame:

    Frame 1   detection  -> box
    Frames 2-4 tracker   -> follow box
    Frame 5   detection  -> re-align

BoxTracker wraps OpenCV's built-in trackers (KCF by default: cheap, CPU
friendly, good enough for an object held roughly still in front of a
camera). If the installed OpenCV build has no tracker API, it degrades
to holding the last box, which is still better than nothing.
"""

from __future__ import annotations

from typing import Optional, Tuple

Box = Tuple[int, int, int, int]


def _make_cv_tracker(kind: str = "KCF"):
    """OpenCV moved trackers between cv2, cv2.legacy, and contrib builds
    over the years — try the known spellings and give up quietly."""
    import cv2

    candidates = [
        getattr(cv2, f"Tracker{kind}_create", None),
        getattr(getattr(cv2, "legacy", None), f"Tracker{kind}_create", None),
        getattr(cv2, f"Tracker{kind}", None),
    ]
    for factory in candidates:
        if factory is None:
            continue
        try:
            tracker = factory.create() if hasattr(factory, "create") else factory()
            return tracker
        except Exception:
            continue
    return None


class BoxTracker:
    """Track one box across frames. Returns None once it loses the box,
    which the caller should treat as "run detection again now"."""

    def __init__(self, kind: str = "KCF", max_misses: int = 3):
        self.kind = kind
        self.max_misses = max_misses
        self._tracker = None
        self._box: Optional[Box] = None
        self._misses = 0
        self.available = False

    def start(self, frame, box: Box) -> bool:
        """(Re)initialise on a freshly detected box."""
        self._box = box
        self._misses = 0
        self._tracker = _make_cv_tracker(self.kind)
        if self._tracker is None:
            self.available = False
            return False
        x1, y1, x2, y2 = box
        try:
            self._tracker.init(frame, (x1, y1, max(1, x2 - x1), max(1, y2 - y1)))
            self.available = True
            return True
        except Exception:
            self._tracker = None
            self.available = False
            return False

    def update(self, frame) -> Optional[Box]:
        if self._tracker is None:
            return self._box  # degraded mode: hold the last known box
        try:
            ok, rect = self._tracker.update(frame)
        except Exception:
            ok, rect = False, None
        if not ok:
            self._misses += 1
            return None if self._misses > self.max_misses else self._box
        x, y, w, h = (int(v) for v in rect)
        self._misses = 0
        self._box = (x, y, x + w, y + h)
        return self._box

    def stop(self):
        self._tracker = None
        self._box = None
        self._misses = 0

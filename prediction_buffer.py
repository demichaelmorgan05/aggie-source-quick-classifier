"""
prediction_buffer.py

Phase 5: never log a category off a single frame.

Frame-by-frame the classifier will disagree with itself, especially while
an item is still moving into position:

    Canned Goods 0.83 / Canned Goods 0.91 / Canned Goods 0.89 /
    Sauce 0.42 / Canned Goods 0.94      ->  Canned Goods, stable

This module keeps a short rolling window and scores it with *weighted
confidence voting*: each frame contributes its confidence to its
category, so one low-confidence disagreement can't outvote several
confident agreements. A result is only reported STABLE when the same
category has won `stable_frame_count` consecutive frames, holds a large
enough share of the weighted vote, and its mean confidence clears
`threshold`.

No cv2, no torch, no camera — pure logic, fully unit-testable.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

from vision_config import StabilityConfig


@dataclass
class StableResult:
    category: Optional[str]
    confidence: float          # weighted mean confidence for the winner
    stable: bool
    streak: int                # consecutive frames this category has led
    vote_share: float          # winner's share of the weighted vote
    samples: int

    @property
    def progress(self) -> float:
        """0..1 — how close we are to declaring stability. Drives the UI
        progress bar."""
        return self._progress

    _progress: float = 0.0


class PredictionBuffer:
    """One per camera feed. Thread-safety is the caller's job (webcam.py
    only touches it from the capture thread)."""

    def __init__(self, config: Optional[StabilityConfig] = None):
        self.config = config or StabilityConfig()
        self._samples: Deque[Tuple[float, str, float]] = deque(maxlen=self.config.window)
        self._streak = 0
        self._streak_category: Optional[str] = None

    def __len__(self):
        return len(self._samples)

    def reset(self):
        """Called on rescan/confirm so the next item starts clean."""
        self._samples.clear()
        self._streak = 0
        self._streak_category = None

    def add(self, prediction: Optional[dict], now: Optional[float] = None) -> StableResult:
        """Add one frame prediction ({"category", "confidence"}) and
        return the current aggregate. `now` is injectable for tests."""
        now = time.monotonic() if now is None else now
        if prediction and prediction.get("category"):
            self._samples.append((now, prediction["category"], float(prediction["confidence"])))
            if prediction["category"] == self._streak_category:
                self._streak += 1
            else:
                self._streak_category = prediction["category"]
                self._streak = 1
        return self.evaluate(now)

    def evaluate(self, now: Optional[float] = None) -> StableResult:
        now = time.monotonic() if now is None else now
        cfg = self.config

        # Drop stale samples — a pause between items should not let the
        # previous item's votes carry over to the next one.
        fresh = [s for s in self._samples if now - s[0] <= cfg.max_age_seconds]
        if len(fresh) != len(self._samples):
            self._samples = deque(fresh, maxlen=cfg.window)
        if not fresh:
            self._streak = 0
            self._streak_category = None
            return StableResult(None, 0.0, False, 0, 0.0, 0, _progress=0.0)

        weights: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        for _, category, confidence in fresh:
            weights[category] += confidence
            counts[category] += 1

        winner = max(weights, key=lambda c: weights[c])
        total_weight = sum(weights.values())
        vote_share = weights[winner] / total_weight if total_weight else 0.0
        mean_confidence = weights[winner] / counts[winner]

        # The streak only counts if it belongs to the current winner.
        streak = self._streak if self._streak_category == winner else 0

        stable = (
            streak >= cfg.stable_frame_count
            and vote_share >= cfg.min_vote_share
            and mean_confidence >= cfg.threshold
        )
        progress = min(1.0, streak / max(cfg.stable_frame_count, 1))
        return StableResult(
            category=winner,
            confidence=round(mean_confidence, 4),
            stable=stable,
            streak=streak,
            vote_share=round(vote_share, 4),
            samples=len(fresh),
            _progress=progress,
        )

    def as_prediction(self, now: Optional[float] = None) -> Optional[dict]:
        """The aggregate in the same {"category", "confidence"} shape the
        rest of the app already speaks, so app.py / handle_key() need no
        new data format."""
        result = self.evaluate(now)
        if result.category is None:
            return None
        return {
            "category": result.category,
            "confidence": result.confidence,
            "stable": result.stable,
            "streak": result.streak,
            "vote_share": result.vote_share,
            "progress": result.progress,
        }


if __name__ == "__main__":
    buf = PredictionBuffer()
    frames = [
        ("Canned Goods", 0.83), ("Canned Goods", 0.91), ("Canned Goods", 0.89),
        ("Condiments and Sauce", 0.42), ("Canned Goods", 0.94),
    ]
    for cat, conf in frames:
        r = buf.add({"category": cat, "confidence": conf})
        print(f"{cat:22} {conf:.2f} -> winner={r.category:22} "
              f"streak={r.streak} share={r.vote_share:.2f} stable={r.stable}")

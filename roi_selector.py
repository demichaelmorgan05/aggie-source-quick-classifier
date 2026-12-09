"""
roi_selector.py

Phases 2, 3 and 6: turn "where is the hand" into "which rectangle should
the classifier actually look at".

This module is pure geometry — no cv2, no mediapipe, no torch — so all of
it is unit-testable without a camera (see test_vision_logic.py).

OPTION A (default, implemented): the ROI is derived from the hand
landmarks alone. Centre is biased from the palm toward the fingertips
(where a held item sticks out), size scales with the measured hand span,
and the box is exponentially smoothed across frames so it doesn't jitter.

OPTION B (hook, not required to run): if an object detector is supplied,
its candidate boxes are scored against the hand — overlap first, then
distance from the fingertips — and the winning box becomes the ROI.
Deliberately NOT "biggest box" or "most central box": in a pantry the
biggest thing on camera is usually a shelf of background stock.

Fallback: with no hands (and none recently), the ROI is the old fixed
centre box, so behaviour degrades to exactly what the project did before.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Protocol, Sequence, Tuple

from hand_tracker import HandObservation
from vision_config import ROIConfig

Box = Tuple[int, int, int, int]


# ----------------------------------------------------------------------
# Small box helpers
# ----------------------------------------------------------------------

def clamp_box(box: Box, width: int, height: int) -> Box:
    x1, y1, x2, y2 = (int(v) for v in box)
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))
    return x1, y1, x2, y2


def box_center(box: Box) -> Tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def box_area(box: Box) -> float:
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def box_iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = box_area(a) + box_area(b) - inter
    return inter / union if union else 0.0


def union_box(a: Box, b: Box) -> Box:
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def point_box_distance(point: Tuple[float, float], box: Box) -> float:
    """0 if the point is inside the box, otherwise the shortest distance
    to its edge."""
    px, py = point
    x1, y1, x2, y2 = box
    dx = max(x1 - px, 0, px - x2)
    dy = max(y1 - py, 0, py - y2)
    return (dx * dx + dy * dy) ** 0.5


def square_box_around(cx: float, cy: float, side: float) -> Box:
    half = side / 2.0
    return int(cx - half), int(cy - half), int(cx + half), int(cy + half)


def fixed_center_box(width: int, height: int, width_frac: float = 0.45,
                     height_frac: float = 0.6) -> Box:
    """The original fixed crop, kept as the fallback path."""
    box_w = int(width * width_frac)
    box_h = int(height * height_frac)
    x1 = (width - box_w) // 2
    y1 = (height - box_h) // 2
    return x1, y1, x1 + box_w, y1 + box_h


# ----------------------------------------------------------------------
# Option B: candidate object detection (hook only)
# ----------------------------------------------------------------------

@dataclass
class Detection:
    box: Box
    confidence: float
    label: Optional[str] = None


class ObjectDetector(Protocol):
    def detect(self, frame) -> List[Detection]:
        ...


def score_detection_for_hand(detection: Detection, hand: HandObservation) -> float:
    """How likely is `detection` to be the thing this hand is holding?

    Overlap with the hand dominates; among non-overlapping candidates the
    one nearest the fingertips wins. Size is used only as a gentle
    tie-breaker penalty, so a huge background shelf box can't win just by
    being huge. Returns a score in roughly 0..1.5; higher is better.
    """
    overlap = box_iou(detection.box, hand.bbox)
    span = max(hand.span, 1.0)
    tip_distance = point_box_distance(hand.fingertip_centroid, detection.box)
    proximity = max(0.0, 1.0 - (tip_distance / (2.5 * span)))
    # Penalise candidates dramatically larger than the hand (shelves,
    # tables, the whole frame).
    size_ratio = box_area(detection.box) / max(span * span, 1.0)
    size_penalty = 0.25 if size_ratio > 9.0 else 0.0
    return (overlap * 1.0) + (proximity * 0.5) + (detection.confidence * 0.15) - size_penalty


def select_held_object(detections: Sequence[Detection], hand: HandObservation,
                       min_score: float = 0.25) -> Optional[Detection]:
    """Pick the detection most likely held by `hand`, or None if nothing
    is convincingly associated with it (in which case the caller should
    fall back to the hand-relative ROI)."""
    best, best_score = None, min_score
    for det in detections:
        score = score_detection_for_hand(det, hand)
        if score > best_score:
            best, best_score = det, score
    return best


class YoloObjectDetector:
    """Optional Option-B detector. Not used unless you pass one into
    ROISelector.select(). Kept here so wiring YOLO in later is a
    constructor call, not a refactor.

    Usage (after `pip install ultralytics`):
        detector = YoloObjectDetector("yolov8n.pt", conf=0.3)
        feed = WebcamClassifierFeed(clf, object_detector=detector)
    """

    def __init__(self, weights: str = "yolov8n.pt", conf: float = 0.3, imgsz: int = 416):
        from ultralytics import YOLO  # local import: optional dependency

        self.model = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz

    def detect(self, frame) -> List[Detection]:
        results = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)
        out: List[Detection] = []
        for r in results:
            names = getattr(r, "names", {}) or {}
            for b in r.boxes:
                x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
                cls_id = int(b.cls[0].item()) if b.cls is not None else -1
                out.append(Detection(
                    box=(x1, y1, x2, y2),
                    confidence=float(b.conf[0].item()),
                    label=names.get(cls_id),
                ))
        return out


# ----------------------------------------------------------------------
# The selector itself
# ----------------------------------------------------------------------

@dataclass
class ROIResult:
    box: Box
    source: str              # "hand" | "hands" | "object" | "hold" | "fixed"
    hand: Optional[HandObservation] = None
    hands: Optional[List[HandObservation]] = None
    detection: Optional[Detection] = None

    @property
    def is_hand_relative(self) -> bool:
        return self.source in ("hand", "hands", "object", "hold")


class ROISelector:
    """Stateful across frames (it smooths and holds), so keep one
    instance per camera feed."""

    def __init__(self, config: Optional[ROIConfig] = None,
                 fallback_width_frac: float = 0.45, fallback_height_frac: float = 0.6):
        self.config = config or ROIConfig()
        self.fallback_width_frac = fallback_width_frac
        self.fallback_height_frac = fallback_height_frac
        self._smoothed: Optional[Box] = None
        self._last_hand_time: float = 0.0
        self._last_result: Optional[ROIResult] = None

    # -- primary hand selection ---------------------------------------

    def _choose_hands(self, hands: Sequence[HandObservation]) -> List[HandObservation]:
        """Highest-scoring hand, plus a second one only if it's close
        enough to plausibly be holding the same item."""
        if not hands:
            return []
        ordered = sorted(hands, key=lambda h: (h.score, h.span), reverse=True)
        primary = ordered[0]
        if not self.config.use_both_hands or len(ordered) == 1:
            return [primary]
        second = ordered[1]
        gap = point_box_distance(box_center(second.bbox), primary.bbox)
        if gap <= self.config.two_hand_gap_frac * max(primary.span, second.span):
            return [primary, second]
        return [primary]

    # -- geometry ------------------------------------------------------

    def hand_roi(self, hand: HandObservation, width: int, height: int) -> Box:
        """Estimated held-object region for a single hand (Option A)."""
        cfg = self.config
        px, py = hand.palm_center
        fx, fy = hand.fingertip_centroid
        w = cfg.fingertip_weight
        cx = px + (fx - px) * w
        cy = py + (fy - py) * w

        # Push further along the palm->fingertip axis: items are usually
        # gripped so that they extend past the fingers.
        dx, dy = fx - px, fy - py
        norm = (dx * dx + dy * dy) ** 0.5
        span = max(hand.span, 1.0)
        if norm > 1e-6:
            cx += (dx / norm) * cfg.forward_bias * span
            cy += (dy / norm) * cfg.forward_bias * span

        side = span * cfg.padding + 2 * cfg.pad_pixels
        smallest = min(width, height)
        side = max(side, cfg.min_size_frac * smallest)
        side = min(side, cfg.max_size_frac * smallest)
        return clamp_box(square_box_around(cx, cy, side), width, height)

    def _smooth(self, box: Box) -> Box:
        a = self.config.smoothing
        if self._smoothed is None or a <= 0:
            self._smoothed = box
            return box
        prev = self._smoothed
        blended = tuple(int(prev[i] * a + box[i] * (1 - a)) for i in range(4))
        self._smoothed = blended  # type: ignore[assignment]
        return blended  # type: ignore[return-value]

    # -- main entry point ---------------------------------------------

    def select(self, frame_width: int, frame_height: int,
               hands: Sequence[HandObservation],
               detections: Optional[Sequence[Detection]] = None,
               now: Optional[float] = None) -> ROIResult:
        """Decide the ROI for this frame.

        `now` is injectable so the hold-over behaviour can be tested
        without sleeping.
        """
        now = time.monotonic() if now is None else now
        chosen = self._choose_hands(hands)

        if chosen:
            self._last_hand_time = now
            primary = chosen[0]

            # Option B: if a detector gave us candidates, prefer the one
            # actually associated with the hand.
            if detections:
                held = select_held_object(detections, primary)
                if held is not None:
                    box = self._smooth(clamp_box(held.box, frame_width, frame_height))
                    result = ROIResult(box=box, source="object", hand=primary,
                                       hands=list(chosen), detection=held)
                    self._last_result = result
                    return result

            box = self.hand_roi(primary, frame_width, frame_height)
            source = "hand"
            if len(chosen) > 1:
                box = union_box(box, self.hand_roi(chosen[1], frame_width, frame_height))
                box = clamp_box(box, frame_width, frame_height)
                source = "hands"
            box = clamp_box(self._smooth(box), frame_width, frame_height)
            result = ROIResult(box=box, source=source, hand=primary, hands=list(chosen))
            self._last_result = result
            return result

        # No hand this frame: briefly hold the last box so a momentary
        # detection miss doesn't yank the crop back to the centre.
        if (self._smoothed is not None
                and now - self._last_hand_time <= self.config.hold_seconds):
            prev = self._last_result
            result = ROIResult(box=clamp_box(self._smoothed, frame_width, frame_height),
                               source="hold",
                               hand=prev.hand if prev else None)
            return result

        self._smoothed = None
        box = fixed_center_box(frame_width, frame_height,
                               self.fallback_width_frac, self.fallback_height_frac)
        result = ROIResult(box=box, source="fixed")
        self._last_result = result
        return result

    def reset(self):
        self._smoothed = None
        self._last_hand_time = 0.0
        self._last_result = None


def crop(frame, box: Box):
    """Crop with an automatic fall back to the full frame if the box is
    degenerate — the classifier must always get *something*."""
    if frame is None:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = clamp_box(box, w, h)
    region = frame[y1:y2, x1:x2]
    return region if region.size else frame

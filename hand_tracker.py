"""
hand_tracker.py

Phase 1: find the worker's hand(s) in a camera frame and report enough
geometry for roi_selector.py to guess where the held item is.

The rest of the project only needs this interface:

    tracker = get_hand_tracker(config)
    hands = tracker.detect(frame)          # list[HandObservation], may be empty

MediaPipe is an optional dependency. If it isn't installed (or fails to
initialise), get_hand_tracker() returns a NullHandTracker that always
reports "no hands", and webcam.py falls back to the old fixed centre box.
The app must never fail to start over a missing vision dependency — same
rule classifier.get_classifier() follows for torch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from vision_config import VisionConfig

Point = Tuple[int, int]
Box = Tuple[int, int, int, int]

# MediaPipe's 21-landmark hand model.
WRIST = 0
FINGERTIP_IDS = (4, 8, 12, 16, 20)     # thumb, index, middle, ring, pinky
PALM_IDS = (0, 1, 5, 9, 13, 17)        # wrist + finger bases


@dataclass
class HandObservation:
    """One detected hand, in pixel coordinates of the frame it came from."""

    landmarks: List[Point]
    bbox: Box                      # (x1, y1, x2, y2) around all landmarks
    palm_center: Point
    fingertip_centroid: Point
    fingertips: List[Point] = field(default_factory=list)
    handedness: str = "Unknown"
    score: float = 1.0

    @property
    def span(self) -> float:
        """Rough hand size in pixels — the larger bbox side. Used as the
        scale reference for ROI padding, so the ROI grows and shrinks as
        the worker moves toward/away from the camera."""
        x1, y1, x2, y2 = self.bbox
        return float(max(x2 - x1, y2 - y1))


def landmarks_to_observation(points: Sequence[Point], handedness: str = "Unknown",
                             score: float = 1.0) -> HandObservation:
    """Build a HandObservation from 21 pixel landmarks.

    Kept separate from any MediaPipe call so tests (and a future
    alternative hand model) can construct observations directly.
    """
    pts = [(int(x), int(y)) for x, y in points]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    bbox = (min(xs), min(ys), max(xs), max(ys))

    def centroid(ids):
        usable = [pts[i] for i in ids if i < len(pts)]
        if not usable:
            return (sum(xs) // len(xs), sum(ys) // len(ys))
        return (
            sum(p[0] for p in usable) // len(usable),
            sum(p[1] for p in usable) // len(usable),
        )

    return HandObservation(
        landmarks=pts,
        bbox=bbox,
        palm_center=centroid(PALM_IDS),
        fingertip_centroid=centroid(FINGERTIP_IDS),
        fingertips=[pts[i] for i in FINGERTIP_IDS if i < len(pts)],
        handedness=handedness,
        score=score,
    )


class BaseHandTracker:
    available = False

    def detect(self, frame) -> List[HandObservation]:
        raise NotImplementedError

    def close(self):
        pass


class NullHandTracker(BaseHandTracker):
    """Reports no hands, ever. The pipeline then uses the fixed centre
    box — i.e. exactly the pre-existing behaviour."""

    available = False

    def detect(self, frame) -> List[HandObservation]:
        return []


class MediaPipeHandTracker(BaseHandTracker):
    """Real-time hand landmarks via MediaPipe Hands.

    model_complexity=0 is the light model — on a normal laptop CPU it
    runs comfortably faster than the detection interval we call it at.
    mediapipe is imported inside __init__ only, so merely importing this
    module never requires it.
    """

    available = True

    def __init__(self, max_hands: int = 2, detection_confidence: float = 0.6,
                 tracking_confidence: float = 0.5, model_complexity: int = 0):
        import mediapipe as mp

        self._mp = mp
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,          # video mode: cheap internal tracking
            max_num_hands=max_hands,
            model_complexity=model_complexity,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

    def detect(self, frame) -> List[HandObservation]:
        import cv2

        if frame is None:
            return []
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)
        if not results.multi_hand_landmarks:
            return []

        handedness_list = results.multi_handedness or []
        observations = []
        for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
            pts = [
                (int(lm.x * w), int(lm.y * h))
                for lm in hand_landmarks.landmark
            ]
            label, score = "Unknown", 1.0
            if i < len(handedness_list) and handedness_list[i].classification:
                cls = handedness_list[i].classification[0]
                label, score = cls.label, float(cls.score)
            observations.append(landmarks_to_observation(pts, label, score))
        return observations

    def close(self):
        try:
            self._hands.close()
        except Exception:
            pass


def get_hand_tracker(config: Optional[VisionConfig] = None) -> BaseHandTracker:
    """Preferred entry point. Real tracker if MediaPipe is importable and
    enabled, NullHandTracker otherwise — never raises."""
    config = config or VisionConfig()
    if not config.use_hand_tracking:
        print("[hand_tracker] Hand tracking disabled — using fixed centre box.")
        return NullHandTracker()
    try:
        return MediaPipeHandTracker(
            max_hands=config.max_hands,
            detection_confidence=config.hand_detection_confidence,
            tracking_confidence=config.hand_tracking_confidence,
        )
    except ImportError:
        print("[hand_tracker] mediapipe not installed — falling back to the "
              "fixed centre box. `pip install mediapipe` to enable hand-relative ROI.")
    except Exception as exc:
        print(f"[hand_tracker] Could not start MediaPipe ({exc}) — using fixed centre box.")
    return NullHandTracker()


if __name__ == "__main__":
    tracker = get_hand_tracker()
    print(f"Tracker: {type(tracker).__name__} (available={tracker.available})")
    import numpy as np
    blank = np.zeros((480, 640, 3), dtype="uint8")
    print("Hands found in a blank frame:", len(tracker.detect(blank)))

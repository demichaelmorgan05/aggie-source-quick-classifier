"""
vision_config.py

One place for every number the hand-tracking / ROI / stability pipeline
cares about. app.py exposes most of these as command-line flags, so they
can be tuned on the pantry's actual laptop without editing code.

Nothing in here imports cv2, mediapipe, or torch — it is pure config, so
it can be imported by tests and by modules that run in manual mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field


# --- The four names called out in the spec, as module-level defaults ---
CLASSIFICATION_THRESHOLD = 0.60   # min (weighted) confidence to call a prediction good
STABLE_FRAME_COUNT = 4            # consecutive agreeing classifications before "STABLE"
ROI_PADDING = 1.9                 # ROI size as a multiple of the measured hand span
DETECTION_INTERVAL = 0.12         # seconds between hand-detection passes (~8 fps)


@dataclass
class ROIConfig:
    """Geometry of the dynamic, hand-relative region of interest."""

    padding: float = ROI_PADDING
    """ROI side length = hand_span * padding. Bigger = more context and
    more background; smaller = tighter on the hand, may clip big boxes."""

    pad_pixels: int = 0
    """Flat extra padding in pixels added after the multiplier."""

    forward_bias: float = 0.22
    """How far to push the ROI centre past the fingertips, as a fraction
    of hand span. 0 centres on the hand; larger values favour the item
    sticking out of the top of the fist."""

    fingertip_weight: float = 0.65
    """Blend between palm centre (0.0) and fingertip centroid (1.0) when
    choosing the ROI centre before forward_bias is applied."""

    min_size_frac: float = 0.20
    """Floor on ROI side length, as a fraction of min(frame_w, frame_h).
    Stops a far-away hand producing a 40px crop the classifier can't use."""

    max_size_frac: float = 0.85
    """Ceiling on ROI side length, so a close-up hand can't turn the ROI
    back into a full-frame crop (which is the bug we're fixing)."""

    smoothing: float = 0.45
    """Exponential smoothing on the box between frames: 0 = no smoothing
    (jittery), 0.9 = very sticky (laggy). Keeps the on-screen box calm."""

    hold_seconds: float = 0.45
    """How long to keep showing/using the last ROI after the hand is lost,
    before falling back to the fixed centre box."""

    use_both_hands: bool = True
    """If two hands are detected close together, union their boxes (an
    item held in two hands). Distant second hands are ignored."""

    two_hand_gap_frac: float = 0.9
    """Max gap between two hand boxes (as a fraction of the larger hand
    span) for them to count as 'holding the same item'."""


@dataclass
class StabilityConfig:
    """Multi-frame prediction stabilisation."""

    window: int = 8
    """How many recent frame predictions to keep."""

    stable_frame_count: int = STABLE_FRAME_COUNT
    threshold: float = CLASSIFICATION_THRESHOLD

    min_vote_share: float = 0.6
    """Winning category must hold this share of the weighted vote."""

    max_age_seconds: float = 2.0
    """Predictions older than this are dropped — so putting an item down
    and picking up a new one doesn't inherit the old item's votes."""


@dataclass
class VisionConfig:
    """Everything app.py / webcam.py need to build the pipeline."""

    detection_interval: float = DETECTION_INTERVAL
    classify_interval: float = 0.25
    """Classification is cheap on a 224px crop, so this can be much
    tighter than the old 0.75s — we now need several frames to agree."""

    use_hand_tracking: bool = True
    debug_overlay: bool = True

    max_hands: int = 2
    hand_detection_confidence: float = 0.6
    hand_tracking_confidence: float = 0.5

    roi: ROIConfig = field(default_factory=ROIConfig)
    stability: StabilityConfig = field(default_factory=StabilityConfig)

    # Fixed-box fallback, used when hand tracking is off/unavailable or
    # the hand has been out of frame for longer than roi.hold_seconds.
    fallback_width_frac: float = 0.45
    fallback_height_frac: float = 0.6

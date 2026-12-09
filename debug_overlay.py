"""
debug_overlay.py

All the "what is the vision system currently seeing" drawing, kept out of
app.py so the UI file stays about layout and keystrokes.

Everything here is switched off by one flag (`app.py --no-debug-overlay`,
or VisionConfig.debug_overlay=False). With it off, the worker still sees
the ROI box, the category, and the confidence — just not the landmark
skeleton, the FPS, or the ROI source tag.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2

# MediaPipe's standard 21-landmark skeleton, as index pairs.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                    # palm base
)

ROI_COLORS = {
    "hand": (0, 220, 0),
    "hands": (0, 220, 0),
    "object": (255, 180, 0),
    "hold": (0, 200, 255),
    "fixed": (0, 165, 255),
}

ROI_LABELS = {
    "hand": "HELD ITEM",
    "hands": "HELD ITEM (2 HANDS)",
    "object": "DETECTED OBJECT",
    "hold": "HOLDING LAST POSITION",
    "fixed": "NO HAND - HOLD ITEM HERE",
}


def scale_point(point, sx: float, sy: float) -> Tuple[int, int]:
    return int(point[0] * sx), int(point[1] * sy)


def scale_box(box, sx: float, sy: float):
    x1, y1, x2, y2 = box
    return int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)


def draw_roi(canvas, box, source: str, stable: bool = False):
    """The one overlay that is always drawn — the worker needs to know
    where the system is looking even with debug off."""
    color = ROI_COLORS.get(source, (0, 165, 255))
    if stable:
        color = (0, 255, 120)
    x1, y1, x2, y2 = box
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)

    label = ROI_LABELS.get(source, "SCAN AREA")
    (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    ly = max(lh + 10, y1)
    cv2.rectangle(canvas, (x1, ly - lh - 12), (x1 + lw + 12, ly), color, -1)
    cv2.putText(canvas, label, (x1 + 6, ly - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)


def draw_hands(canvas, hands, sx: float, sy: float):
    """Landmark skeleton + hand bounding box, for development."""
    for hand in hands:
        pts = [scale_point(p, sx, sy) for p in hand.landmarks]
        for a, b in HAND_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                cv2.line(canvas, pts[a], pts[b], (200, 200, 200), 1)
        for i, p in enumerate(pts):
            color = (0, 140, 255) if i in (4, 8, 12, 16, 20) else (255, 255, 255)
            cv2.circle(canvas, p, 3, color, -1)

        hx1, hy1, hx2, hy2 = scale_box(hand.bbox, sx, sy)
        cv2.rectangle(canvas, (hx1, hy1), (hx2, hy2), (160, 160, 160), 1)
        cv2.circle(canvas, scale_point(hand.palm_center, sx, sy), 5, (255, 0, 200), -1)
        cv2.circle(canvas, scale_point(hand.fingertip_centroid, sx, sy), 5, (0, 255, 255), -1)


def draw_detections(canvas, detections, sx: float, sy: float, chosen_box=None):
    """Option B only: candidate boxes, with the selected one highlighted."""
    for det in detections:
        box = scale_box(det.box, sx, sy)
        picked = chosen_box is not None and det.box == tuple(chosen_box)
        color = (255, 180, 0) if picked else (110, 110, 110)
        cv2.rectangle(canvas, (box[0], box[1]), (box[2], box[3]), color, 2 if picked else 1)
        if det.label:
            cv2.putText(canvas, f"{det.label} {det.confidence:.2f}",
                        (box[0], max(12, box[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)


def draw_stability_bar(canvas, x: int, y: int, width: int, prediction: Optional[dict],
                       stable_frame_count: int):
    """Progress toward a stable prediction — this is what tells the
    worker 'hold it still half a second longer' vs 'go ahead'."""
    height = 14
    cv2.rectangle(canvas, (x, y), (x + width, y + height), (70, 70, 70), 1)
    if not prediction:
        cv2.putText(canvas, "NO ITEM DETECTED", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)
        return

    progress = float(prediction.get("progress", 0.0))
    stable = bool(prediction.get("stable"))
    color = (0, 255, 120) if stable else (0, 200, 255)
    filled = int(width * max(0.0, min(1.0, progress)))
    if filled > 0:
        cv2.rectangle(canvas, (x, y), (x + filled, y + height), color, -1)

    streak = prediction.get("streak", 0)
    text = "STABLE - PRESS ENTER" if stable else f"STABILIZING {streak}/{stable_frame_count}"
    cv2.putText(canvas, text, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)


def draw_debug_footer(canvas, state, x: int, y: int):
    """FPS, ROI source, hand count, last error — development only."""
    bits = [
        f"{state.fps:.0f} fps",
        f"roi={state.roi_source}",
        f"hands={len(state.hands)}",
    ]
    if state.raw_prediction:
        bits.append(f"frame={state.raw_prediction['category']} "
                    f"{state.raw_prediction['confidence']:.2f}")
    cv2.putText(canvas, "   ".join(bits), (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1)
    if state.last_error:
        cv2.putText(canvas, state.last_error[:70], (x, y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 255), 1)

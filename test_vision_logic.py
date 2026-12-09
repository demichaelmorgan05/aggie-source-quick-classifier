"""
test_vision_logic.py

Headless tests for the new vision pipeline: no camera, no MediaPipe, no
display. Synthetic hand landmarks stand in for real detections, so all of
the geometry and stability logic can be verified on any machine.

Run: python3 test_vision_logic.py
"""

import numpy as np

from hand_tracker import landmarks_to_observation
from prediction_buffer import PredictionBuffer
from roi_selector import (
    Detection,
    ROISelector,
    box_center,
    crop,
    fixed_center_box,
    select_held_object,
)
from vision_config import ROIConfig, StabilityConfig

FRAME_W, FRAME_H = 640, 480


def fake_hand(cx: int, cy: int, size: int = 100, score: float = 0.95):
    """21 synthetic landmarks shaped roughly like a hand centred on
    (cx, cy): wrist below, fingertips above."""
    s = size / 2
    pts = [(cx, cy + s)]                                   # 0 wrist
    for finger in range(5):
        x = cx + int((finger - 2) * s * 0.35)
        for joint in range(4):                              # base -> tip
            y = cy + int(s * (0.4 - 0.45 * joint))
            pts.append((x, y))
    return landmarks_to_observation(pts, "Right", score)


def approx(a, b, tol):
    return abs(a - b) <= tol


# ----------------------------------------------------------------------

def test_roi_follows_the_hand():
    selector = ROISelector(ROIConfig(smoothing=0.0))
    left = selector.select(FRAME_W, FRAME_H, [fake_hand(150, 240)])
    selector.reset()
    right = selector.select(FRAME_W, FRAME_H, [fake_hand(500, 240)])

    lx, _ = box_center(left.box)
    rx, _ = box_center(right.box)
    assert left.source == "hand" and right.source == "hand"
    assert rx - lx > 250, (left.box, right.box)
    # And neither is the old fixed box.
    assert left.box != fixed_center_box(FRAME_W, FRAME_H)
    print("test_roi_follows_the_hand: PASS")


def test_roi_scales_with_hand_size_and_stays_bounded():
    cfg = ROIConfig(smoothing=0.0)
    selector = ROISelector(cfg)
    small = selector.select(FRAME_W, FRAME_H, [fake_hand(320, 240, size=60)]).box
    selector.reset()
    big = selector.select(FRAME_W, FRAME_H, [fake_hand(320, 240, size=220)]).box

    small_side = small[2] - small[0]
    big_side = big[2] - big[0]
    assert big_side > small_side, (small_side, big_side)

    smallest = min(FRAME_W, FRAME_H)
    assert small_side >= cfg.min_size_frac * smallest - 2
    assert big_side <= cfg.max_size_frac * smallest + 2
    # Always inside the frame.
    for box in (small, big):
        assert 0 <= box[0] < box[2] <= FRAME_W
        assert 0 <= box[1] < box[3] <= FRAME_H
    print("test_roi_scales_with_hand_size_and_stays_bounded: PASS")


def test_roi_clamped_at_frame_edge():
    selector = ROISelector(ROIConfig(smoothing=0.0))
    box = selector.select(FRAME_W, FRAME_H, [fake_hand(10, 10, size=140)]).box
    assert box[0] >= 0 and box[1] >= 0 and box[2] <= FRAME_W and box[3] <= FRAME_H, box
    assert box[2] > box[0] and box[3] > box[1], box
    print("test_roi_clamped_at_frame_edge: PASS")


def test_no_hand_holds_then_falls_back_to_fixed_box():
    cfg = ROIConfig(smoothing=0.0, hold_seconds=0.5)
    selector = ROISelector(cfg)
    held = selector.select(FRAME_W, FRAME_H, [fake_hand(500, 200)], now=100.0)

    # Momentary detection miss: keep the last box.
    soon = selector.select(FRAME_W, FRAME_H, [], now=100.2)
    assert soon.source == "hold" and soon.box == held.box, (soon, held)

    # Hand gone for good: back to the original fixed centre box.
    later = selector.select(FRAME_W, FRAME_H, [], now=101.0)
    assert later.source == "fixed", later
    assert later.box == fixed_center_box(FRAME_W, FRAME_H, 0.45, 0.6)
    print("test_no_hand_holds_then_falls_back_to_fixed_box: PASS")


def test_smoothing_damps_jitter():
    selector = ROISelector(ROIConfig(smoothing=0.8))
    first = selector.select(FRAME_W, FRAME_H, [fake_hand(200, 240)])
    jumped = selector.select(FRAME_W, FRAME_H, [fake_hand(430, 240)])
    moved = box_center(jumped.box)[0] - box_center(first.box)[0]
    assert 0 < moved < 200, moved  # moves toward the hand, but not instantly
    print("test_smoothing_damps_jitter: PASS")


def test_held_object_beats_bigger_and_more_central_background():
    hand = fake_hand(520, 300, size=120)
    candidates = [
        Detection(box=(0, 0, 400, 400), confidence=0.9, label="shelf"),        # biggest
        Detection(box=(280, 200, 360, 280), confidence=0.85, label="box"),     # most central
        Detection(box=(470, 240, 580, 360), confidence=0.55, label="can"),     # in the hand
    ]
    picked = select_held_object(candidates, hand)
    assert picked is not None and picked.label == "can", picked
    print("test_held_object_beats_bigger_and_more_central_background: PASS")


def test_unrelated_detections_are_rejected():
    hand = fake_hand(560, 380, size=90)
    far = [Detection(box=(0, 0, 120, 120), confidence=0.9, label="cereal")]
    assert select_held_object(far, hand) is None
    # And the selector then falls back to the hand-relative ROI.
    selector = ROISelector(ROIConfig(smoothing=0.0))
    result = selector.select(FRAME_W, FRAME_H, [hand], far)
    assert result.source == "hand", result.source
    print("test_unrelated_detections_are_rejected: PASS")


def test_two_hands_union_only_when_close():
    selector = ROISelector(ROIConfig(smoothing=0.0))
    close = selector.select(FRAME_W, FRAME_H, [fake_hand(300, 240), fake_hand(360, 240)])
    assert close.source == "hands", close.source

    selector.reset()
    far = selector.select(FRAME_W, FRAME_H, [fake_hand(80, 240), fake_hand(600, 240)])
    assert far.source == "hand", far.source
    print("test_two_hands_union_only_when_close: PASS")


# ----------------------------------------------------------------------

def test_stability_needs_agreement():
    buf = PredictionBuffer(StabilityConfig(stable_frame_count=4, threshold=0.6))
    seq = [("Canned Goods", 0.83), ("Canned Goods", 0.91), ("Canned Goods", 0.89)]
    for cat, conf in seq:
        r = buf.add({"category": cat, "confidence": conf})
    assert not r.stable, "three frames should not be enough"

    r = buf.add({"category": "Condiments and Sauce", "confidence": 0.42})
    assert r.category == "Canned Goods", "one weak disagreement must not flip the winner"
    assert not r.stable

    for _ in range(4):
        r = buf.add({"category": "Canned Goods", "confidence": 0.94})
    assert r.stable and r.category == "Canned Goods", r
    print("test_stability_needs_agreement: PASS")


def test_low_confidence_never_becomes_stable():
    buf = PredictionBuffer(StabilityConfig(stable_frame_count=3, threshold=0.6))
    for _ in range(8):
        r = buf.add({"category": "Snacks", "confidence": 0.45})
    assert r.category == "Snacks" and not r.stable, r
    print("test_low_confidence_never_becomes_stable: PASS")


def test_flapping_predictions_never_stabilize():
    buf = PredictionBuffer(StabilityConfig(stable_frame_count=3, threshold=0.5))
    for i in range(10):
        cat = "Snacks" if i % 2 == 0 else "Hygiene"
        r = buf.add({"category": cat, "confidence": 0.9})
    assert not r.stable, r
    print("test_flapping_predictions_never_stabilize: PASS")


def test_stale_votes_expire():
    buf = PredictionBuffer(StabilityConfig(stable_frame_count=2, threshold=0.5,
                                           max_age_seconds=1.0))
    buf.add({"category": "Hygiene", "confidence": 0.95}, now=10.0)
    buf.add({"category": "Hygiene", "confidence": 0.95}, now=10.1)
    assert buf.evaluate(now=10.2).stable
    assert buf.evaluate(now=12.0).category is None, "old item's votes must not carry over"
    print("test_stale_votes_expire: PASS")


def test_reset_clears_buffer():
    buf = PredictionBuffer(StabilityConfig(stable_frame_count=2, threshold=0.5))
    for _ in range(4):
        buf.add({"category": "Snacks", "confidence": 0.9})
    buf.reset()
    assert len(buf) == 0 and buf.as_prediction() is None
    print("test_reset_clears_buffer: PASS")


# ----------------------------------------------------------------------

def test_pipeline_ignores_background_item():
    """End-to-end without a camera: a frame with a distinctive 'held'
    patch under the hand and a big distracting patch in the background.
    A colour-reading stand-in classifier must see only the held patch."""
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype="uint8")
    frame[:, :] = (30, 30, 30)
    frame[0:220, 0:300] = (255, 0, 0)     # big background item (blue)
    hand = fake_hand(480, 300, size=120)

    selector = ROISelector(ROIConfig(smoothing=0.0))
    roi = selector.select(FRAME_W, FRAME_H, [hand])
    x1, y1, x2, y2 = roi.box
    frame[y1:y2, x1:x2] = (0, 0, 255)     # the held item (red)

    region = crop(frame, roi.box)
    b, g, r = region[:, :, 0].mean(), region[:, :, 1].mean(), region[:, :, 2].mean()
    assert r > 200 and b < 40, ("ROI picked up background instead of held item", b, g, r)

    # And the old fixed box would have swallowed the background item.
    fixed = crop(frame, fixed_center_box(FRAME_W, FRAME_H))
    assert fixed[:, :, 0].mean() > region[:, :, 0].mean()
    print("test_pipeline_ignores_background_item: PASS")


def test_full_loop_stabilizes_on_held_item():
    """Detection -> ROI -> crop -> classify -> buffer, 10 frames, with a
    hand that drifts across the frame."""
    buf = PredictionBuffer(StabilityConfig(stable_frame_count=4, threshold=0.6))
    selector = ROISelector(ROIConfig(smoothing=0.4))
    result = None

    for i in range(10):
        frame = np.full((FRAME_H, FRAME_W, 3), 30, dtype="uint8")
        frame[0:200, 0:260] = (255, 0, 0)  # background clutter
        hand = fake_hand(300 + i * 12, 260, size=120)
        roi = selector.select(FRAME_W, FRAME_H, [hand], now=100.0 + i * 0.25)
        x1, y1, x2, y2 = roi.box
        frame[y1:y2, x1:x2] = (0, 0, 255)

        region = crop(frame, roi.box)
        redness = float(region[:, :, 2].mean()) / 255.0
        prediction = {"category": "Canned Goods" if redness > 0.5 else "Snacks",
                      "confidence": round(0.6 + 0.35 * redness, 3)}
        result = buf.add(prediction, now=100.0 + i * 0.25)

    assert result.stable and result.category == "Canned Goods", result
    print("test_full_loop_stabilizes_on_held_item: PASS")


if __name__ == "__main__":
    test_roi_follows_the_hand()
    test_roi_scales_with_hand_size_and_stays_bounded()
    test_roi_clamped_at_frame_edge()
    test_no_hand_holds_then_falls_back_to_fixed_box()
    test_smoothing_damps_jitter()
    test_held_object_beats_bigger_and_more_central_background()
    test_unrelated_detections_are_rejected()
    test_two_hands_union_only_when_close()
    test_stability_needs_agreement()
    test_low_confidence_never_becomes_stable()
    test_flapping_predictions_never_stabilize()
    test_stale_votes_expire()
    test_reset_clears_buffer()
    test_pipeline_ignores_background_item()
    test_full_loop_stabilizes_on_held_item()
    print("\nAll vision-logic tests passed.")

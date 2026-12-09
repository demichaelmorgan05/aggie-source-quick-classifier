"""
capture_training_images.py

A standalone tool for building data/train/ — the labeled photo set
train_classifier.py needs. Not part of the live app; run this
separately, ahead of time, to build up your dataset.

Hold an item in the same hand-relative scan box the live app uses (same
hand tracker, same ROI geometry), press the number key for its category,
and a cropped photo is saved straight into
data/train/<category>/. Repeat with many different items, angles, and
lighting per category.

Usage:
    python3 capture_training_images.py
    python3 capture_training_images.py --camera 1 --out data/train

Shortcuts (same layout as app.py, for muscle memory):
    1 = Canned Goods       4 = Snacks
    2 = Condiments/Sauce   5 = Hygiene
    3 = Grains and Pasta   6 = Baking Mixes
    Q / ESC = quit
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

import window_icon

from classifier import DISPLAY_TO_CLASS
from hand_tracker import get_hand_tracker
from roi_selector import ROISelector, crop
from vision_config import VisionConfig

KEY_TO_CATEGORY = {
    ord("1"): "Canned Goods",
    ord("2"): "Condiments and Sauce",
    ord("3"): "Grains and Pasta",
    ord("4"): "Snacks",
    ord("5"): "Hygiene",
    ord("6"): "Baking Mixes",
}
KEY_QUIT = {ord("q"), ord("Q"), 27}

WINDOW_NAME = "CAPTURE TRAINING IMAGES"


def count_existing(out_root: Path) -> dict:
    counts = {}
    for category, folder in DISPLAY_TO_CLASS.items():
        d = out_root / folder
        counts[category] = len(list(d.glob("*.jpg"))) if d.exists() else 0
    return counts


def main():
    parser = argparse.ArgumentParser(description="Capture labeled training photos for the pantry classifier")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--out", default="data/train", help="Output root (ImageFolder layout)")
    parser.add_argument("--roi-width", type=float, default=0.45,
                        help="Fallback fixed-box width fraction (used when no hand is visible)")
    parser.add_argument("--roi-height", type=float, default=0.6,
                        help="Fallback fixed-box height fraction (used when no hand is visible)")
    parser.add_argument("--no-hands", action="store_true",
                        help="Capture from the fixed centre box instead of the hand-relative ROI")
    parser.add_argument("--roi-padding", type=float, default=None,
                        help="ROI size as a multiple of hand span (must match app.py for best results)")
    args = parser.parse_args()
    window_icon.use_own_taskbar_icon()

    # Use the SAME ROI logic as the live app, so the photos the model
    # trains on look like the crops it will actually be asked to
    # classify. Mismatch here is a classic accuracy killer.
    config = VisionConfig()
    config.use_hand_tracking = not args.no_hands
    config.fallback_width_frac = args.roi_width
    config.fallback_height_frac = args.roi_height
    if args.roi_padding is not None:
        config.roi.padding = args.roi_padding
    hands_tracker = get_hand_tracker(config)
    roi_selector = ROISelector(config.roi, args.roi_width, args.roi_height)

    out_root = Path(args.out)
    for folder in DISPLAY_TO_CLASS.values():
        (out_root / folder).mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open camera index {args.camera}. Check the index and try again.")
        return

    flash_msg, flash_until = None, 0.0
    counts = count_existing(out_root)

    cv2.namedWindow(WINDOW_NAME)
    window_icon.set_opencv_window_icon(WINDOW_NAME)
    print("Hold an item in the box and press its category number. Q to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed.")
                break

            h, w = frame.shape[:2]
            hands = hands_tracker.detect(frame)
            roi = roi_selector.select(w, h, hands)
            x1, y1, x2, y2 = roi.box
            display = frame.copy()
            color = (0, 220, 0) if roi.is_hand_relative else (0, 165, 255)
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 3)
            hint = "HELD ITEM" if roi.is_hand_relative else "NO HAND - HOLD ITEM HERE"
            cv2.putText(display, hint, (x1, max(20, y1 - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            info_y = h - 130
            for i, cat in enumerate(KEY_TO_CATEGORY.values()):
                cv2.putText(display, f"{i+1}={cat} ({counts.get(cat, 0)})", (10, info_y + i * 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            if flash_msg and time.monotonic() < flash_until:
                cv2.putText(display, flash_msg, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(30) & 0xFF

            if key in KEY_QUIT:
                break
            if key in KEY_TO_CATEGORY:
                category = KEY_TO_CATEGORY[key]
                folder = DISPLAY_TO_CLASS[category]
                region = crop(frame, (x1, y1, x2, y2))
                if region is not None and region.size:
                    stamp = time.strftime("%Y%m%d_%H%M%S")
                    ms = int(time.time() * 1000) % 1000
                    filename = out_root / folder / f"{stamp}_{ms:03d}.jpg"
                    cv2.imwrite(str(filename), region)
                    counts[category] = counts.get(category, 0) + 1
                    flash_msg, flash_until = f"Saved {category} ({counts[category]} total)", time.monotonic() + 1.0
    finally:
        cap.release()
        hands_tracker.close()
        cv2.destroyAllWindows()

    print("\nFinal counts:")
    for cat, n in counts.items():
        print(f"  {cat}: {n}")


if __name__ == "__main__":
    main()

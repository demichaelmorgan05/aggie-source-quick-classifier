"""
capture_training_images.py

Training-image capture tool for the pantry classifier.

Pipeline used while collecting examples:
    webcam
      -> MediaPipe hand tracking
      -> YOLO object detections
      -> hand/object association
      -> selected held-object ROI
      -> operator presses 1-6
      -> object crop saved to data/train/<category>/

By default this script REQUIRES an object lock before saving an image.
That keeps the classifier dataset focused on the detected product instead
of accidentally training on a large hand/background crop.

Usage:
    python capture_training_images.py
    python capture_training_images.py --camera 1
    python capture_training_images.py --yolo yolov8n.pt
    python capture_training_images.py --allow-fallback

Shortcuts:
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

from classifier import DISPLAY_TO_CLASS
from hand_tracker import get_hand_tracker
from roi_selector import ROISelector, YoloObjectDetector, crop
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

WINDOW_NAME = "CAPTURE TRAINING IMAGES - YOLO + HAND"


def count_existing(out_root: Path) -> dict:
    counts = {}
    for category, folder in DISPLAY_TO_CLASS.items():
        d = out_root / folder
        counts[category] = len(list(d.glob("*.jpg"))) if d.exists() else 0
    return counts


def source_color(source: str):
    if source == "object":
        return (0, 220, 0)       # green
    if source in ("hand", "hands", "hold"):
        return (0, 165, 255)     # orange
    return (0, 0, 255)           # red


def source_hint(source: str) -> str:
    if source == "object":
        return "OBJECT LOCKED - PRESS 1-6 TO SAVE"
    if source in ("hand", "hands"):
        return "HAND FOUND - WAITING FOR YOLO OBJECT"
    if source == "hold":
        return "HOLDING LAST ROI - WAIT FOR OBJECT LOCK"
    return "NO HAND / OBJECT - HOLD ITEM UP"


def main():
    parser = argparse.ArgumentParser(
        description="Capture YOLO-localized, manually labeled pantry training photos"
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--out", default="data/train", help="Output root (ImageFolder layout)")
    parser.add_argument(
        "--yolo",
        default="yolov8n.pt",
        help="YOLO weights used to localize the held object (default: yolov8n.pt)",
    )
    parser.add_argument(
        "--yolo-conf",
        type=float,
        default=0.30,
        help="YOLO detection confidence threshold (default: 0.30)",
    )
    parser.add_argument(
        "--yolo-imgsz",
        type=int,
        default=416,
        help="YOLO inference image size (default: 416)",
    )
    parser.add_argument("--roi-width", type=float, default=0.45)
    parser.add_argument("--roi-height", type=float, default=0.6)
    parser.add_argument("--roi-padding", type=float, default=None)
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Allow saving hand/fixed ROI crops when YOLO has no object lock",
    )
    args = parser.parse_args()

    config = VisionConfig()
    config.use_hand_tracking = True
    config.fallback_width_frac = args.roi_width
    config.fallback_height_frac = args.roi_height
    if args.roi_padding is not None:
        config.roi.padding = args.roi_padding

    hands_tracker = get_hand_tracker(config)
    roi_selector = ROISelector(config.roi, args.roi_width, args.roi_height)

    print(f"[capture] Loading YOLO detector: {args.yolo}")
    try:
        detector = YoloObjectDetector(
            args.yolo,
            conf=args.yolo_conf,
            imgsz=args.yolo_imgsz,
        )
    except Exception as exc:
        print(f"[capture] Could not load YOLO detector: {exc}")
        hands_tracker.close()
        return

    out_root = Path(args.out)
    for folder in DISPLAY_TO_CLASS.values():
        (out_root / folder).mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open camera index {args.camera}. Check the index and try again.")
        hands_tracker.close()
        return

    flash_msg, flash_until = None, 0.0
    counts = count_existing(out_root)

    cv2.namedWindow(WINDOW_NAME)
    print()
    print("Hold an item up.")
    print("Wait for the box to say OBJECT LOCKED.")
    print("Then press 1-6 for the correct category. Q to quit.")
    print()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed.")
                break

            h, w = frame.shape[:2]

            # 1) Locate the hand.
            hands = hands_tracker.detect(frame)

            # 2) Detect candidate objects.
            try:
                detections = detector.detect(frame)
            except Exception as exc:
                detections = []
                flash_msg = f"YOLO ERROR: {type(exc).__name__}"
                flash_until = time.monotonic() + 1.5

            # 3) Let ROISelector decide which detected object is most
            #    associated with the hand. If nothing matches, it falls
            #    back to the existing hand-relative ROI.
            roi = roi_selector.select(w, h, hands, detections=detections)
            x1, y1, x2, y2 = roi.box

            display = frame.copy()
            color = source_color(roi.source)

            cv2.rectangle(display, (x1, y1), (x2, y2), color, 3)
            cv2.putText(
                display,
                source_hint(roi.source),
                (x1, max(24, y1 - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
            )

            # Show what the generic YOLO model thinks the selected object is.
            # This label is NOT used as the pantry category label.
            if roi.detection is not None:
                label = roi.detection.label or "object"
                conf = roi.detection.confidence
                cv2.putText(
                    display,
                    f"YOLO: {label} {conf:.0%}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

            # Show current dataset counts.
            info_y = max(60, h - 130)
            for i, cat in enumerate(KEY_TO_CATEGORY.values()):
                cv2.putText(
                    display,
                    f"{i+1}={cat} ({counts.get(cat, 0)})",
                    (10, info_y + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                )

            if flash_msg and time.monotonic() < flash_until:
                cv2.putText(
                    display,
                    flash_msg,
                    (10, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    (0, 255, 255),
                    2,
                )

            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(1) & 0xFF

            if key in KEY_QUIT:
                break

            if key in KEY_TO_CATEGORY:
                category = KEY_TO_CATEGORY[key]

                # Default behavior: only save a true detector-selected crop.
                # This prevents hand/background fallback crops from quietly
                # contaminating the category training dataset.
                if roi.source != "object" and not args.allow_fallback:
                    flash_msg = "NOT SAVED - WAIT FOR OBJECT LOCK"
                    flash_until = time.monotonic() + 1.2
                    print(f"[capture] Not saved ({category}): ROI source is '{roi.source}', not 'object'.")
                    continue

                folder = DISPLAY_TO_CLASS[category]
                region = crop(frame, (x1, y1, x2, y2))

                if region is not None and region.size:
                    stamp = time.strftime("%Y%m%d_%H%M%S")
                    ms = int(time.time() * 1000) % 1000
                    filename = out_root / folder / f"{stamp}_{ms:03d}.jpg"

                    if cv2.imwrite(str(filename), region):
                        counts[category] = counts.get(category, 0) + 1
                        flash_msg = f"SAVED {category} ({counts[category]} total)"
                        flash_until = time.monotonic() + 1.0
                        print(
                            f"[capture] Saved {category}: {filename} "
                            f"(roi={roi.source})"
                        )
                    else:
                        flash_msg = "SAVE FAILED"
                        flash_until = time.monotonic() + 1.2

    finally:
        cap.release()
        hands_tracker.close()
        cv2.destroyAllWindows()

    print("\nFinal counts:")
    for cat, n in counts.items():
        print(f"  {cat}: {n}")


if __name__ == "__main__":
    main()

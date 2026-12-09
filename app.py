"""
app.py

The only place the webcam, hand tracker, classifier, controller
(spreadsheet+log+undo), and keyboard all meet. Everything else in this
project can be developed and tested independently of this file:

    - excel_manager.py / session_log.py / pantry_controller.py work with
      no camera and no ML at all (see their own __main__ smoke tests).
    - classifier.py works with no camera (mock classifier / unit test
      with a blank frame).
    - hand_tracker.py / roi_selector.py / prediction_buffer.py are pure
      geometry and logic (see test_vision_logic.py) — no camera needed.
    - webcam.py needs a camera but not the UI.

This file's job is just: draw a big simple screen, read keystrokes, and
call PantryController methods. All key-handling logic lives in
PantryApp.handle_key() as a plain method (no cv2 calls inside it) so it
can be unit-tested without a display — see test_app_logic.py.

Keyboard shortcuts (also shown on screen):
    1-6       = manually select a category, +1 immediately
    ENTER     = accept the current AI prediction
    BACKSPACE / R = reject / rescan (clear current prediction, no change)
    U         = undo last action
    D         = toggle details overlay (hand landmarks, FPS, ROI source)
    Q / ESC   = quit
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import cv2

import window_icon
import numpy as np

import debug_overlay
from classifier import get_classifier, CATEGORIES
from corrections import save_correction_async
from excel_manager import ExcelManager, ExcelManagerError
from pantry_controller import PantryController
from roi_selector import crop as crop_roi
from vision_config import VisionConfig
from webcam import WebcamClassifierFeed, compute_roi_box

# Key codes (cv2.waitKey, low byte)
KEY_ENTER = {13, 10}
KEY_BACKSPACE = {8}
KEY_R = {ord("r"), ord("R")}
KEY_U = {ord("u"), ord("U")}
KEY_D = {ord("d"), ord("D")}
KEY_QUIT = {ord("q"), ord("Q"), 27}  # 27 = ESC
KEY_TO_CATEGORY = {
    ord("1"): "Canned Goods",
    ord("2"): "Condiments and Sauce",
    ord("3"): "Grains and Pasta",
    ord("4"): "Snacks",
    ord("5"): "Hygiene",
    ord("6"): "Baking Mixes",
}

CONFIRMATION_DISPLAY_SECONDS = 1.2
LOGGED_DISPLAY_SECONDS = 1.8

WINDOW_NAME = "FOOD PANTRY QUICK CLASSIFIER"
DISPLAY_SIZE = (960, 720)  # width, height of the app window
CAM_W, CAM_H = 640, 480     # camera area (top-left); category panel fills the right

# Colours (BGR)
BG = (28, 24, 22)
PANEL = (48, 42, 38)
TEXT = (235, 235, 235)
MUTED = (150, 150, 150)
GREEN = (90, 220, 90)
AMBER = (0, 200, 255)
ORANGE = (0, 140, 255)
RED = (70, 70, 235)
BLUE = (235, 190, 90)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def limit_torch_threads():
    """The AI model and the YOLO detector both use PyTorch, and by default
    each grabs every CPU core, so they fight each other and the video.
    Half the cores is as fast for one model and leaves room for the rest."""
    try:
        import os
        import torch
        torch.set_num_threads(max(2, (os.cpu_count() or 4) // 2))
    except Exception:
        pass


def _text(canvas, text, org, scale, color, thickness=1):
    cv2.putText(canvas, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def _keycap(canvas, label, top_left, color=(210, 210, 210)) -> int:
    """Draw a keyboard-key style box with `label`; returns its right edge x."""
    (tw, _), _ = cv2.getTextSize(label, FONT, 0.6, 2)
    x, y = top_left
    bw = max(30, tw + 16)
    cv2.rectangle(canvas, (x, y), (x + bw, y + 30), color, 2)
    _text(canvas, label, (x + (bw - tw) // 2, y + 22), 0.6, color, 2)
    return x + bw


def _confidence_bar(canvas, x, y, width, conf, threshold, color):
    """How sure the AI is, with a white tick at the 'sure enough' line."""
    height = 14
    cv2.rectangle(canvas, (x, y), (x + width, y + height), PANEL, -1)
    filled = int(width * max(0.0, min(1.0, conf)))
    if filled > 0:
        cv2.rectangle(canvas, (x, y), (x + filled, y + height), color, -1)
    tx = x + int(width * threshold)
    cv2.line(canvas, (tx, y - 4), (tx, y + height + 4), TEXT, 2)


class PantryApp:
    def __init__(self, workbook_path: str, camera_index: int = 0,
                 weights_path: str = "models/pantry_classifier.pt",
                 save_corrections: bool = True,
                 config: Optional[VisionConfig] = None,
                 object_detector=None,
                 roi_width_frac: Optional[float] = None,
                 roi_height_frac: Optional[float] = None,
                 classifier_backend: str = "auto",
                 background_load: bool = False,
                 yolo_path: Optional[str] = None):
        """background_load=True: open the window and camera right away and
        load the AI model (and the optional YOLO detector at yolo_path) on
        a background thread. Number keys work while it loads."""
        self.config = config or VisionConfig()
        if roi_width_frac is not None:
            self.config.fallback_width_frac = roi_width_frac
        if roi_height_frac is not None:
            self.config.fallback_height_frac = roi_height_frac

        self.excel = ExcelManager(workbook_path)
        try:
            self.excel.load()
            self.excel_ok = True
            self.excel_error = None
        except ExcelManagerError as exc:
            # The app still starts. Manual mode + everything else works;
            # only the actual spreadsheet write will fail (and report
            # why) until this is fixed.
            self.excel_ok = False
            self.excel_error = str(exc)

        self.controller = PantryController(self.excel)
        self.ai_status: Optional[str] = None  # None = AI ready
        if background_load:
            self.classifier = None
            self.ai_status = "Starting the AI..."
        else:
            self.classifier = get_classifier(weights_path, backend=classifier_backend)
        self.feed = WebcamClassifierFeed(
            self.classifier,
            camera_index=camera_index,
            config=self.config,
            object_detector=object_detector,
        ).start()
        if background_load:
            threading.Thread(target=self._load_models, args=(weights_path, classifier_backend, yolo_path),
                             daemon=True).start()
        self.save_corrections = save_corrections

        self.manual_mode = not self.feed.camera_available
        self.flash_message: Optional[str] = None
        self.flash_until = 0.0
        self.flash_kind = "info"
        self.last_logged: Optional[str] = None
        self.status_message: Optional[str] = None

    # ------------------------------------------------------------------
    # Pure key-handling logic (no cv2 calls) — unit-testable directly.
    # ------------------------------------------------------------------

    def handle_key(self, key: int, current_prediction: Optional[dict], current_frame=None) -> Optional[str]:
        """
        Process one keypress. Returns a short status string describing
        what happened (or None if the key wasn't recognized), and has
        the side effect of updating the workbook / undo stack / flash
        message as appropriate.

        `current_prediction` / `current_frame` are passed in explicitly
        (rather than read from self.feed) so this method can be unit
        tested without a running camera thread.
        """
        key = key & 0xFF

        if key in KEY_QUIT:
            return "QUIT"

        if key in KEY_D:
            self.config.debug_overlay = not self.config.debug_overlay
            self._flash("DETAILS ON" if self.config.debug_overlay else "DETAILS OFF")
            return "TOGGLE_DEBUG"

        if key in KEY_U:
            undone = self.controller.undo_last()
            if undone is None:
                self._flash("NOTHING TO UNDO" if not self.controller.last_error else self.controller.last_error,
                            kind="error")
                return "UNDO_FAILED"
            self._flash(f"UNDONE  -1 {undone.category.upper()}")
            return "UNDO"

        if key in KEY_R or key in KEY_BACKSPACE:
            self.feed.clear_prediction()
            self._flash("RESCANNING - hold the item up again")
            return "RESCAN"

        if key in KEY_ENTER:
            if current_prediction is None:
                self._flash("NO GUESS YET - hold item up or press 1-6", kind="error")
                return "NO_PREDICTION"
            category = current_prediction["category"]
            ok = self._confirm(category, source="AI_CONFIRMED")
            return "CONFIRM_AI" if ok else "CONFIRM_FAILED"

        if key in KEY_TO_CATEGORY:
            category = KEY_TO_CATEGORY[key]
            # If this overrides a different AI prediction, save it as a
            # correction example in the background — never blocks input.
            if (
                current_prediction is not None
                and current_prediction["category"] != category
                and current_frame is not None
            ):
                crop = self._crop_to_roi(current_frame)
                if self.save_corrections:
                    save_correction_async(crop, category, current_prediction["category"])
                self._learn_async(crop, category)
            ok = self._confirm(category, source="MANUAL")
            return "CONFIRM_MANUAL" if ok else "CONFIRM_FAILED"

        return None

    def _load_models(self, weights_path: str, backend: str, yolo_path: Optional[str]):
        """Background start-up: the AI first (it matters most), then the
        optional YOLO detector. The video is already running meanwhile."""
        t0 = time.monotonic()
        try:
            limit_torch_threads()
            self.ai_status = "Loading the AI model..."
            clf = get_classifier(weights_path, backend=backend)
            self.ai_status = "Warming up the AI..."
            try:
                clf.classify(np.zeros((224, 224, 3), dtype="uint8"))  # first run is the slow one
            except Exception:
                pass
            self.classifier = clf
            self.feed.set_classifier(clf)
            self.ai_status = None
            print(f"[app] AI ready after {time.monotonic() - t0:.1f}s")
        except Exception as exc:
            self.ai_status = f"AI failed to load ({exc}). Use keys 1-6."
            print(f"[app] {self.ai_status}")
            return
        if yolo_path:
            try:
                from roi_selector import YoloObjectDetector
                self.feed.set_object_detector(YoloObjectDetector(yolo_path))
                print(f"[app] item detector ready after {time.monotonic() - t0:.1f}s")
            except Exception as exc:
                print(f"[app] Could not load YOLO detector ({exc}) — continuing with hand-only ROI.")

    def _learn_async(self, crop, category: str):
        """If the classifier can learn on the fly (CLIP), add the corrected
        crop as a new reference photo right away. Runs on a background
        thread so the keypress never waits on the model."""
        add_example = getattr(self.classifier, "add_example", None)
        if add_example is None or crop is None:
            return

        def _run():
            try:
                add_example(crop, category)
            except Exception as exc:
                print(f"[app] Could not learn from correction ({exc})")

        threading.Thread(target=_run, daemon=True).start()

    def _confirm(self, category: str, source: str) -> bool:
        ok = self.controller.confirm_category(category, source=source)
        if ok:
            self.last_logged = category
            self._flash(f"LOGGED  +1 {category.upper()}", kind="logged")
            # Also clears the stabilisation buffer, so the next item
            # starts voting from scratch instead of inheriting this one.
            self.feed.clear_prediction()
        else:
            self._flash(self.controller.last_error or "SAVE FAILED", kind="error")
        return ok

    def _flash(self, message: str, kind: str = "info"):
        """kind: "logged" (green banner), "error" (red) or "info" (blue)."""
        self.flash_message = message
        self.flash_kind = kind
        seconds = LOGGED_DISPLAY_SECONDS if kind == "logged" else CONFIRMATION_DISPLAY_SECONDS
        self.flash_until = time.monotonic() + seconds

    def _crop_to_roi(self, frame):
        """Crop a raw camera frame to the same region the classifier
        actually looked at — now the dynamic hand-relative ROI, not a
        fixed box — so saved correction images match what the model saw
        rather than the whole cluttered room."""
        if frame is None:
            return None
        h, w = frame.shape[:2]
        return crop_roi(frame, self.feed.current_roi_box(w, h))

    # ------------------------------------------------------------------
    # Drawing (cv2-dependent; kept separate from handle_key on purpose)
    # ------------------------------------------------------------------

    def build_display_frame(self, camera_frame, prediction: Optional[dict], state=None) -> np.ndarray:
        """Screen layout (960x720):

            +---------------------------+-------------+
            |  camera (aspect kept)     | key + count |
            |  with the scan box        | per category|
            +---------------------------+-------------+
            |  current guess, % sure, what to do next |
            |  key bar                                |
            +-----------------------------------------+
        """
        w, h = DISPLAY_SIZE
        canvas = np.full((h, w, 3), BG, dtype="uint8")
        stable = bool(prediction and prediction.get("stable"))
        now = time.monotonic()
        flash_on = bool(self.flash_message and now < self.flash_until)

        # ---------------- camera (top-left) ----------------
        cv2.rectangle(canvas, (0, 0), (CAM_W - 1, CAM_H - 1), (0, 0, 0), -1)
        if camera_frame is not None:
            frame_h, frame_w = camera_frame.shape[:2]
            # Keep the camera's shape (no stretching); centre it.
            scale = min(CAM_W / frame_w, CAM_H / frame_h)
            dw, dh = int(frame_w * scale), int(frame_h * scale)
            ox, oy = (CAM_W - dw) // 2, (CAM_H - dh) // 2
            view = cv2.resize(camera_frame, (dw, dh))  # draw overlays on this, then paste

            if state is not None:
                roi_box = state.roi_box or compute_roi_box(
                    frame_w, frame_h,
                    self.config.fallback_width_frac, self.config.fallback_height_frac)
                roi_source = state.roi_source
            else:
                roi_box = compute_roi_box(
                    frame_w, frame_h,
                    self.config.fallback_width_frac, self.config.fallback_height_frac)
                roi_source = "fixed"

            debug_overlay.draw_roi(view, debug_overlay.scale_box(roi_box, scale, scale),
                                   roi_source, stable=stable)
            if state is not None and self.config.debug_overlay:
                debug_overlay.draw_hands(view, state.hands, scale, scale)
                if state.detections:
                    debug_overlay.draw_detections(view, state.detections, scale, scale,
                                                  chosen_box=roi_box)
            canvas[oy:oy + dh, ox:ox + dw] = view
        else:
            _text(canvas, "NO CAMERA FOUND", (40, CAM_H // 2 - 20), 1.1, ORANGE, 2)
            _text(canvas, "You can still log items: press 1-6.", (40, CAM_H // 2 + 25),
                  0.7, TEXT, 1)

        if state is not None and self.config.debug_overlay:
            cv2.rectangle(canvas, (0, CAM_H - 50), (CAM_W, CAM_H - 20), (0, 0, 0), -1)
            debug_overlay.draw_debug_footer(canvas, state, 12, CAM_H - 30)

        # Feedback banner across the bottom of the camera view.
        if flash_on:
            color = {"logged": GREEN, "error": RED}.get(self.flash_kind, BLUE)
            overlay = canvas.copy()
            cv2.rectangle(overlay, (0, CAM_H - 70), (CAM_W, CAM_H), color, -1)
            cv2.addWeighted(overlay, 0.88, canvas, 0.12, 0, canvas)
            _text(canvas, self.flash_message, (20, CAM_H - 38), 0.85, (0, 0, 0), 2)
            if self.flash_kind == "logged":
                _text(canvas, "Wrong? Press U to undo", (20, CAM_H - 12), 0.55, (0, 0, 0), 1)
                cv2.rectangle(canvas, (0, 0), (CAM_W - 1, CAM_H - 1), GREEN, 6)

        # ---------------- category panel (top-right) ----------------
        try:
            counts = self.controller.today_counts()
        except ExcelManagerError:
            counts = {c: "?" for c in CATEGORIES}
        px = CAM_W + 16
        _text(canvas, "TODAY'S COUNT", (px, 38), 0.7, TEXT, 2)
        _text(canvas, "press a number to log that category", (px, 62), 0.42, MUTED, 1)
        guessed = prediction["category"] if prediction else None
        just_logged = self.last_logged if (flash_on and self.flash_kind == "logged") else None
        row_h = 64
        for i, (key, cat) in enumerate(sorted(KEY_TO_CATEGORY.items())):
            y0 = 82 + i * row_h
            x0, x1 = CAM_W + 10, w - 10
            y1 = y0 + row_h - 10
            if cat == just_logged:
                cv2.rectangle(canvas, (x0, y0), (x1, y1), GREEN, -1)
                fg = (0, 0, 0)
            else:
                cv2.rectangle(canvas, (x0, y0), (x1, y1), PANEL, -1)
                fg = TEXT
                if cat == guessed:
                    low = float(prediction["confidence"]) < self.config.stability.threshold
                    ring = ORANGE if low else (GREEN if stable else AMBER)
                    cv2.rectangle(canvas, (x0, y0), (x1, y1), ring, 3)
            _keycap(canvas, chr(key), (x0 + 10, y0 + 12), color=fg)
            _text(canvas, cat.replace(" and ", " & "), (x0 + 52, y0 + 34), 0.55, fg, 1)
            n = str(counts.get(cat, "?"))
            (tw, _), _ = cv2.getTextSize(n, FONT, 0.8, 2)
            _text(canvas, n, (x1 - 12 - tw, y0 + 36), 0.8, fg, 2)

        # ---------------- current guess (bottom) ----------------
        y = CAM_H + 52
        threshold = self.config.stability.threshold
        if prediction is not None:
            conf = float(prediction["confidence"])
            low = conf < threshold
            color = ORANGE if low else (GREEN if stable else AMBER)
            label = prediction["category"].upper()
            _text(canvas, label, (30, y), 1.3, color, 3)
            (lw, _), _ = cv2.getTextSize(label, FONT, 1.3, 3)
            _text(canvas, f"{conf * 100:.0f}% sure", (50 + lw, y), 0.8, color, 2)

            _confidence_bar(canvas, 30, y + 20, 440, conf, threshold, color)

            if low:
                hint = "Not sure. Press 1-6 to pick the right category."
            elif stable:
                hint = "Press ENTER to log it  (or 1-6 if it's wrong)"
            else:
                streak = prediction.get("streak", 0)
                need = self.config.stability.stable_frame_count
                hint = f"Hold it still...  ({streak}/{need})"
            _text(canvas, hint, (30, y + 76), 0.75, color, 2)
        elif not self.manual_mode and self.ai_status:
            dots = "." * (1 + int(now * 2) % 3)
            _text(canvas, self.ai_status.rstrip(".") + dots, (30, y), 1.0, AMBER, 2)
            _text(canvas, "Takes a few seconds. You can log items with 1-6 now.",
                  (30, y + 42), 0.7, MUTED, 1)
        elif not self.manual_mode:
            _text(canvas, "Hold an item up inside the box", (30, y), 1.0, TEXT, 2)
            _text(canvas, "or press 1-6 to log it yourself", (30, y + 42), 0.7, MUTED, 1)
        else:
            _text(canvas, "Manual mode", (30, y), 1.0, TEXT, 2)
            _text(canvas, "Press 1-6 to log an item", (30, y + 42), 0.7, MUTED, 1)

        if not self.excel_ok:
            _text(canvas, "SPREADSHEET DID NOT LOAD - items will NOT be saved",
                  (30, h - 66), 0.6, RED, 2)

        # ---------------- key bar (very bottom) ----------------
        bar_y = h - 44
        cv2.rectangle(canvas, (0, bar_y - 10), (w, h), PANEL, -1)
        x = 20
        for cap, what in (("ENTER", "Log it"), ("1-6", "Pick category"), ("U", "Undo"),
                          ("R", "Rescan"), ("D", "Details"), ("Q", "Quit")):
            x = _keycap(canvas, cap, (x, bar_y)) + 8
            _text(canvas, what, (x, bar_y + 22), 0.55, TEXT, 1)
            (tw, _), _ = cv2.getTextSize(what, FONT, 0.55, 1)
            x += tw + 24

        return canvas

    # ------------------------------------------------------------------

    def run(self):
        if not self.excel_ok:
            print(f"[app] WARNING: workbook did not load: {self.excel_error}")
            print("[app] The UI will still run, but confirmations will fail until this is fixed.")

        cv2.namedWindow(WINDOW_NAME)
        window_icon.set_opencv_window_icon(WINDOW_NAME)
        try:
            while True:
                state = self.feed.get_state()
                frame, prediction = state.frame, state.prediction
                self.manual_mode = not self.feed.camera_available

                display = self.build_display_frame(frame, prediction, state)
                cv2.imshow(WINDOW_NAME, display)

                key = cv2.waitKey(15)
                if key == -1:
                    continue
                result = self.handle_key(key, prediction, frame)
                if result == "QUIT":
                    break
        finally:
            self.feed.stop()
            cv2.destroyAllWindows()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Food Pantry Quick Classifier")
    parser.add_argument("--workbook", default="pantry_counts.xlsx",
                         help="Path to the pantry's Excel workbook")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument("--weights", default="models/pantry_classifier.pt",
                         help="Path to trained MobileNet weights (only used if CLIP is unavailable "
                              "or --classifier mobilenet)")
    parser.add_argument("--classifier", choices=["auto", "clip", "mobilenet", "mock"], default="auto",
                         help="Which identifier to use. auto = CLIP, then trained MobileNet, then mock")
    parser.add_argument("--no-corrections", action="store_true",
                         help="Disable saving correction images on manual override")

    # --- Vision pipeline tuning ---
    parser.add_argument("--no-hands", action="store_true",
                         help="Disable hand tracking and use the old fixed centre box")
    parser.add_argument("--no-debug-overlay", action="store_true",
                         help="Hide landmarks/FPS/ROI-source overlays (toggle live with D)")
    parser.add_argument("--roi-padding", type=float, default=None,
                         help="ROI size as a multiple of hand span (default 1.9)")
    parser.add_argument("--roi-forward-bias", type=float, default=None,
                         help="How far past the fingertips to push the ROI centre (default 0.22)")
    parser.add_argument("--detect-interval", type=float, default=None,
                         help="Seconds between hand-detection passes (default 0.12)")
    parser.add_argument("--classify-interval", type=float, default=None,
                         help="Seconds between classifier runs (default 0.25)")
    parser.add_argument("--stable-frames", type=int, default=None,
                         help="Agreeing frames required before a prediction is STABLE (default 4)")
    parser.add_argument("--confidence", type=float, default=None,
                         help="Confidence threshold for a stable prediction (default 0.60)")
    parser.add_argument("--yolo", default=None,
                         help="Optional Option-B object detector weights (e.g. yolov8n.pt); "
                              "requires `pip install ultralytics`")

    # Fixed-box fallback (only used when no hand is visible)
    parser.add_argument("--roi-width", type=float, default=0.45,
                         help="Fallback box width as a fraction of frame width (0-1)")
    parser.add_argument("--roi-height", type=float, default=0.6,
                         help="Fallback box height as a fraction of frame height (0-1)")
    args = parser.parse_args()
    window_icon.use_own_taskbar_icon()

    config = VisionConfig()
    config.use_hand_tracking = not args.no_hands
    config.debug_overlay = not args.no_debug_overlay
    config.fallback_width_frac = args.roi_width
    config.fallback_height_frac = args.roi_height
    if args.roi_padding is not None:
        config.roi.padding = args.roi_padding
    if args.roi_forward_bias is not None:
        config.roi.forward_bias = args.roi_forward_bias
    if args.detect_interval is not None:
        config.detection_interval = args.detect_interval
    if args.classify_interval is not None:
        config.classify_interval = args.classify_interval
    if args.stable_frames is not None:
        config.stability.stable_frame_count = args.stable_frames
    if args.confidence is not None:
        config.stability.threshold = args.confidence

    app = PantryApp(
        workbook_path=args.workbook,
        camera_index=args.camera,
        weights_path=args.weights,
        save_corrections=not args.no_corrections,
        config=config,
        classifier_backend=args.classifier,
        background_load=True,       # window + video first, AI loads meanwhile
        yolo_path=args.yolo,
    )
    app.run()


if __name__ == "__main__":
    main()

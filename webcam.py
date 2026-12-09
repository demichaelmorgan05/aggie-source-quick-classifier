"""
webcam.py

Continuous webcam capture + hand-relative ROI + periodic classification,
all on a background thread so the keyboard/UI loop in app.py is never
blocked waiting on the camera, the hand tracker, or the model.

Per-frame pipeline (all inside _run_loop):

    frame
      -> hand_tracker.detect()        every DETECTION_INTERVAL seconds
      -> roi_selector.select()        dynamic ROI that moves with the hand
      -> crop
      -> classifier.classify()        every classify_interval seconds
      -> prediction_buffer.add()      multi-frame stabilisation
      -> latest_prediction            read by app.py, confirmed by a human

Unchanged rules from before: the classifier never runs on every frame,
only the latest prediction is kept, and nothing in this file ever touches
the spreadsheet — a human keypress in app.py is still the only thing that
does.

Threads (so the video never waits on a model):
    capture thread   reads the camera as fast as it delivers (~30 fps),
                     publishes the frame, hands a crop to the classifier
    detect thread    hand tracker + optional YOLO on the newest frame,
                     updates the ROI box
    classify thread  the AI model on the newest crop
The classifier and object detector can be attached after start()
(set_classifier / set_object_detector), so the window and live video can
appear immediately while the big models load in the background.

What changed: the crop is no longer a fixed centre box. It follows the
worker's hand, which is what stops a can of soup on the shelf behind them
from driving the prediction. If MediaPipe isn't installed or no hand is
visible, the ROI falls back to the old fixed centre box, so this module
still works exactly as it used to in the worst case.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

import cv2

from classifier import BaseClassifier
from hand_tracker import BaseHandTracker, HandObservation, get_hand_tracker
from prediction_buffer import PredictionBuffer
from roi_selector import Detection, ObjectDetector, ROISelector, crop, fixed_center_box
from vision_config import VisionConfig


def compute_roi_box(width: int, height: int, width_frac: float = 0.45, height_frac: float = 0.6):
    """Fixed centre box — kept for capture_training_images.py and as the
    no-hand fallback. The live crop is now chosen by ROISelector; this is
    only the floor it falls back to."""
    return fixed_center_box(width, height, width_frac, height_frac)


@dataclass
class VisionState:
    """One consistent snapshot for the UI to draw. Everything app.py
    needs about the current frame comes from here, so drawing code never
    reads half-updated attributes off the feed."""

    frame = None
    roi_box: Optional[tuple] = None
    roi_source: str = "fixed"
    hands: List[HandObservation] = field(default_factory=list)
    prediction: Optional[dict] = None       # stabilised aggregate
    raw_prediction: Optional[dict] = None   # most recent single frame
    detections: List[Detection] = field(default_factory=list)
    camera_available: bool = False
    fps: float = 0.0
    last_error: Optional[str] = None


class WebcamClassifierFeed:
    def __init__(
        self,
        classifier: Optional[BaseClassifier],
        camera_index: int = 0,
        config: Optional[VisionConfig] = None,
        hand_tracker: Optional[BaseHandTracker] = None,
        object_detector: Optional[ObjectDetector] = None,
        classify_interval_seconds: Optional[float] = None,
        roi_width_frac: Optional[float] = None,
        roi_height_frac: Optional[float] = None,
    ):
        self.config = config or VisionConfig()
        # Backwards-compatible overrides (old call sites passed these).
        if classify_interval_seconds is not None:
            self.config.classify_interval = classify_interval_seconds
        if roi_width_frac is not None:
            self.config.fallback_width_frac = roi_width_frac
        if roi_height_frac is not None:
            self.config.fallback_height_frac = roi_height_frac

        self.classifier = classifier
        self.camera_index = camera_index
        self.object_detector = object_detector

        # Created on the detect thread if not given, so start() returns at once.
        self.hand_tracker = hand_tracker
        self.roi_selector = ROISelector(
            self.config.roi,
            fallback_width_frac=self.config.fallback_width_frac,
            fallback_height_frac=self.config.fallback_height_frac,
        )
        self.buffer = PredictionBuffer(self.config.stability)

        self._cap = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._lock = threading.Lock()
        # Classification runs on its own thread so a slow model (SigLIP
        # takes ~0.5 s on a laptop CPU) never freezes the video feed.
        self._classify_thread: Optional[threading.Thread] = None
        self._detect_thread: Optional[threading.Thread] = None
        self._frame_ready = threading.Event()
        self._frame_seq = 0
        self._crop_ready = threading.Event()
        self._pending_crop = None          # (crop, timestamp, generation)
        self._generation = 0               # bumped by clear_prediction()

        self.latest_frame = None
        self.latest_prediction: Optional[dict] = None
        self.latest_raw_prediction: Optional[dict] = None
        self.latest_roi_box: Optional[tuple] = None
        self.latest_roi_source: str = "fixed"
        self.latest_hands: List[HandObservation] = []
        self.latest_detections: List[Detection] = []
        self.camera_available = False
        self.last_error: Optional[str] = None
        self.fps = 0.0

    # -- compatibility shims: old code read these directly -------------

    @property
    def roi_width_frac(self) -> float:
        return self.config.fallback_width_frac

    @property
    def roi_height_frac(self) -> float:
        return self.config.fallback_height_frac

    @property
    def hand_tracking_active(self) -> bool:
        return bool(getattr(self.hand_tracker, "available", False))

    def set_classifier(self, classifier: BaseClassifier):
        """Attach the AI once it has finished loading."""
        self.classifier = classifier

    def set_object_detector(self, detector: ObjectDetector):
        self.object_detector = detector

    # ------------------------------------------------------------------

    def start(self):
        """Try to open the camera and start the background loop. If the
        camera can't be opened, camera_available stays False and the app
        falls back to Manual Mode — this never raises."""
        try:
            self._cap = cv2.VideoCapture(self.camera_index)
            # Ask for a sensible size/rate; the camera ignores what it can't do.
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self._cap.set(cv2.CAP_PROP_FPS, 30)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not self._cap.isOpened():
                raise RuntimeError(f"Could not open camera index {self.camera_index}")
            self.camera_available = True
        except Exception as exc:
            self.last_error = str(exc)
            self.camera_available = False
            return self

        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self._detect_thread = threading.Thread(target=self._detect_loop, daemon=True)
        self._detect_thread.start()
        self._classify_thread = threading.Thread(target=self._classify_loop, daemon=True)
        self._classify_thread.start()
        return self

    def stop(self):
        self._running = False
        self._crop_ready.set()
        self._frame_ready.set()
        if self._detect_thread is not None:
            self._detect_thread.join(timeout=2)
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self._classify_thread is not None:
            self._classify_thread.join(timeout=2)
        if self._cap is not None:
            self._cap.release()
        try:
            if self.hand_tracker is not None:
                self.hand_tracker.close()
        except Exception:
            pass

    # ------------------------------------------------------------------

    def _run_loop(self):
        """Capture thread: only reads frames and hands out work. Nothing
        slow happens here, so the preview runs at the camera's own rate."""
        last_classify = 0.0
        frames, fps_window_start = 0, time.monotonic()

        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                self.camera_available = False
                self.last_error = "Camera read failed — lost connection."
                break

            now = time.monotonic()
            frames += 1
            if now - fps_window_start >= 1.0:
                self.fps = frames / (now - fps_window_start)
                frames, fps_window_start = 0, now

            h, w = frame.shape[:2]
            with self._lock:
                self.latest_frame = frame
                self._frame_seq += 1
                roi_box = self.latest_roi_box
            self._frame_ready.set()

            if roi_box is None:
                roi_box = compute_roi_box(w, h, self.config.fallback_width_frac,
                                          self.config.fallback_height_frac)

            # --- Classification (rate-limited, ROI only) ---------------
            # Hand the newest crop to the classifier thread. If it is still
            # busy with the previous one, this crop simply replaces the
            # waiting one, so the model always sees the freshest view.
            if self.classifier is not None and now - last_classify >= self.config.classify_interval:
                last_classify = now
                with self._lock:
                    self._pending_crop = (crop(frame, roi_box).copy(), now, self._generation)
                self._crop_ready.set()
            else:
                # Keep the aggregate fresh (stale votes expire on their
                # own) even on frames we don't classify.
                with self._lock:
                    self.latest_prediction = self.buffer.as_prediction(now)

    def _detect_loop(self):
        """Detect thread: hand tracker (+ optional YOLO) on the newest
        frame, at most every detection_interval seconds."""
        if self.hand_tracker is None:
            try:
                self.hand_tracker = get_hand_tracker(self.config)
            except Exception as exc:
                self.last_error = f"Hand tracker error: {exc}"
                return
        last_seq = -1
        while self._running:
            self._frame_ready.wait(timeout=0.5)
            self._frame_ready.clear()
            with self._lock:
                frame, seq = self.latest_frame, self._frame_seq
            if frame is None or seq == last_seq:
                continue
            last_seq = seq
            started = time.monotonic()
            h, w = frame.shape[:2]
            try:
                hands = self.hand_tracker.detect(frame)
            except Exception as exc:
                hands = []
                self.last_error = f"Hand tracker error: {exc}"

            detections: List[Detection] = []
            detector = self.object_detector
            if detector is not None:
                try:
                    detections = list(detector.detect(frame))
                except Exception as exc:
                    self.last_error = f"Object detector error: {exc}"

            now = time.monotonic()
            roi = self.roi_selector.select(w, h, hands, detections, now=now)
            with self._lock:
                self.latest_hands = hands
                self.latest_detections = detections
                self.latest_roi_box = roi.box
                self.latest_roi_source = roi.source

            spare = self.config.detection_interval - (time.monotonic() - started)
            if spare > 0:
                time.sleep(spare)

    def _classify_loop(self):
        base_max_age = self.config.stability.max_age_seconds
        avg_latency = None
        while self._running:
            self._crop_ready.wait(timeout=0.5)
            self._crop_ready.clear()
            with self._lock:
                job, self._pending_crop = self._pending_crop, None
            if job is None or self.classifier is None:
                continue
            region, taken_at, generation = job
            started = time.monotonic()
            try:
                raw = self.classifier.classify(region)
            except Exception as exc:
                # A classifier hiccup must never crash the feed or
                # block manual controls.
                self.last_error = f"Classifier error: {exc}"
                continue
            now = time.monotonic()
            # Slow models produce fewer votes per second. Stretch how long
            # votes stay valid so enough of them can agree to go STABLE.
            took = now - started
            avg_latency = took if avg_latency is None else 0.8 * avg_latency + 0.2 * took
            stab = self.config.stability
            stab.max_age_seconds = max(base_max_age, (stab.stable_frame_count + 1) * avg_latency * 1.3)
            with self._lock:
                if generation != self._generation:
                    continue  # item was confirmed/rescanned meanwhile; drop stale vote
                self.buffer.add(raw, now=taken_at)
                self.latest_raw_prediction = raw
                self.latest_prediction = self.buffer.as_prediction(now)

    # ------------------------------------------------------------------

    def get_frame_and_prediction(self):
        """Thread-safe (frame, stabilised prediction) snapshot. Unchanged
        signature, so app.py's existing loop keeps working."""
        with self._lock:
            return self.latest_frame, self.latest_prediction

    def get_state(self) -> VisionState:
        """Everything the UI needs in one consistent snapshot."""
        with self._lock:
            state = VisionState(
                roi_box=self.latest_roi_box,
                roi_source=self.latest_roi_source,
                hands=list(self.latest_hands),
                prediction=self.latest_prediction,
                raw_prediction=self.latest_raw_prediction,
                detections=list(self.latest_detections),
                camera_available=self.camera_available,
                fps=self.fps,
                last_error=self.last_error,
            )
            state.frame = self.latest_frame
            return state

    def current_roi_box(self, frame_width: int, frame_height: int):
        """ROI in camera-frame coordinates, falling back to the fixed box
        if nothing has been detected yet."""
        with self._lock:
            box = self.latest_roi_box
        if box is None:
            return compute_roi_box(frame_width, frame_height,
                                   self.config.fallback_width_frac,
                                   self.config.fallback_height_frac)
        return box

    def clear_prediction(self):
        """Called on rescan/confirm so a stale prediction — or stale
        votes — from the previous item can never carry into the next."""
        with self._lock:
            self._generation += 1
            self._pending_crop = None
            self.latest_prediction = None
            self.latest_raw_prediction = None
            self.buffer.reset()

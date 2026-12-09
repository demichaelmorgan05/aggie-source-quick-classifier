# Technical notes (development README)

> These are the original developer notes, kept for the module-by-module
> details. Some parts describe earlier phases (mock classifier, MobileNet
> training). The current identifier is SigLIP 2 zero-shot; see the main
> [README](../README.md) for the up-to-date overview.

## Food Pantry Quick Classifier

A lightweight computer-vision **extension** for an existing food pantry
Excel workbook — not a replacement for it. The spreadsheet stays the
system of record; this just makes logging fast during busy
distribution periods.

```
physical item → webcam → hand detection → held-object ROI
             → fast AI category prediction → multi-frame stabilization
             → human confirmation or override
             → direct update to the existing Excel Quantity Output cell
```

The human operator is always in control. AI is an assistant, not a
dependency — manual mode works with zero cameras, zero trained models,
and zero internet.

## How the pieces fit together

| File | Responsibility | Needs camera/ML? |
|---|---|---|
| `excel_manager.py` | The *only* code that touches the workbook. One tab per day plus a Summary tab; logs each item as a row, undo marks it Undone. | No |
| `session_log.py` | Append-only audit log (`logs/session_log.csv`) + in-memory undo stack. | No |
| `pantry_controller.py` | Glue between the workbook and the log/undo — `confirm_category()`, `undo_last()`. This is what makes Manual Mode possible. | No |
| `classifier.py` | `MockClassifier` (random, for testing) and `MobileNetClassifier` (real model). `get_classifier()` picks the real one if trained weights exist, else falls back automatically. | Only for the real model |
| `vision_config.py` | Every tunable in one place: `ROI_PADDING`, `DETECTION_INTERVAL`, `STABLE_FRAME_COUNT`, `CLASSIFICATION_THRESHOLD`, smoothing, hold time. Pure config, no imports. | No |
| `hand_tracker.py` | MediaPipe Hands wrapper → landmarks, palm centre, fingertip centroid, hand bbox. Falls back to `NullHandTracker` if mediapipe is missing. | Yes (mediapipe) |
| `roi_selector.py` | Turns hand geometry into the held-object ROI (Option A), scores detector candidates against the hand (Option B), smooths and holds the box, falls back to the fixed centre box. Pure geometry — no cv2/mediapipe. | No |
| `prediction_buffer.py` | Rolling window + weighted confidence voting → `stable` / `streak` / `vote_share`. Pure logic. | No |
| `tracker.py` | *Optional* OpenCV box tracker for running detection less often. Not wired in by default — MediaPipe's own tracking is enough. | No |
| `debug_overlay.py` | All development overlays: landmark skeleton, hand bbox, ROI + source, candidate boxes, stability bar, FPS. Toggle with `D`. | Yes |
| `webcam.py` | Background thread: capture → hand detect (every `DETECTION_INTERVAL`) → dynamic ROI → crop → classify (every `classify_interval`) → stabilize. Always keeps the *latest* prediction available without blocking the UI. | Yes |
| `corrections.py` | Saves a frame into `data/corrections/<category>/` in the background whenever a worker overrides the AI, for future retraining. | No (writes to disk only) |
| `app.py` | The UI: draws the live feed + prediction + today's counts, reads keyboard input, calls into `pantry_controller`. `handle_key()` has no `cv2` calls in it, so it's unit-testable without a display. | Yes (for the live window) |
| `train_classifier.py` | Standalone script to train/retrain the real model from labeled images. Run occasionally, not part of the live app. | Yes (torch/torchvision) |
| `create_sample_workbook.py` | Builds `demo_pantry_counts.xlsx` with a few days of made-up counts, for demos. Never touches the real `pantry_counts.xlsx`. | No |

## Setup

```bash
pip install -r requirements.txt
```

Phases 1–5 (spreadsheet, keyboard controls, undo, logging, mock
classifier) only need `openpyxl`, `opencv-python`, and `numpy`. `mediapipe` is
needed for the hand-relative ROI — without it the app prints a notice
and uses the old fixed centre box. `torch`
and `torchvision` are only needed once you train and use the real
model (Phase 6+) — if they aren't installed, `classifier.py` prints a
notice and quietly uses `MockClassifier` instead of crashing.

## Running it

```bash
# Against the included sample workbook, camera 0, mock classifier
# (until models/pantry_classifier.pt exists):
python3 app.py --workbook pantry_counts.xlsx

# Against the pantry's real workbook:
python3 app.py --workbook "/path/to/Pantry Output Log.xlsx"

# Once a real model is trained:
python3 app.py --workbook "/path/to/Pantry Output Log.xlsx" --weights models/pantry_classifier.pt
```

If no camera is available (or the given index fails to open), the app
starts directly in Manual Mode — the number keys still work exactly
the same.

## Keyboard shortcuts

```
1 = Canned Goods        4 = Snacks
2 = Condiments/Sauce    5 = Hygiene
3 = Grains and Pasta    6 = Baking Mixes

ENTER          = accept the current AI prediction
BACKSPACE / R  = reject / rescan (clears the current prediction, no spreadsheet change)
U              = undo the last confirmed action
D              = toggle the debug overlay (landmarks, FPS, ROI source)
Q / ESC        = quit
```

Every number key press is a direct, immediate +1 — nothing waits on
the AI, and nothing requires navigating a menu. If a number key
overrides a *different* category than the one the AI is currently
showing, that frame is saved under `data/corrections/<category>/` in
the background for future training.

## How the held-object ROI works

The old pipeline classified a **fixed box in the centre of the frame**,
so a shelf of canned goods behind the worker could drive the prediction.
It now classifies a box that **follows the worker's hand**:

```
frame
  → hand_tracker.detect()      MediaPipe Hands, every DETECTION_INTERVAL (0.12s)
  → roi_selector.select()      ROI centred between palm and fingertips,
                               sized from the measured hand span,
                               smoothed + clamped to the frame
  → crop
  → classifier.classify()      unchanged — same model, smaller/cleaner crop
  → prediction_buffer.add()    weighted confidence voting over N frames
  → human confirms (ENTER) or overrides (1-6)
  → pantry_controller → excel_manager
```

Degradation is deliberate and layered, so this can't make the app
*less* reliable than it was:

| Situation | Behaviour |
|---|---|
| Hand visible | ROI follows the hand |
| Hand momentarily lost | Last ROI held for `hold_seconds` (0.45s) |
| Hand gone / mediapipe missing / `--no-hands` | Old fixed centre box |
| Classifier or tracker throws | Error logged, feed keeps running |
| Camera missing | Manual Mode, number keys unchanged |

### Tuning

All defaults live in `vision_config.py` and are exposed as flags:

```bash
python3 app.py --roi-padding 2.2        # bigger ROI (large boxes/bags)
python3 app.py --roi-forward-bias 0.35  # item sticks further past the fingers
python3 app.py --stable-frames 3        # confirm faster, slightly less stable
python3 app.py --confidence 0.7         # stricter before showing STABLE
python3 app.py --detect-interval 0.2    # cheaper on a slow laptop
python3 app.py --no-debug-overlay       # clean screen for real shifts
python3 app.py --no-hands               # revert to the original fixed box
```

`ROI_PADDING` is a multiple of the measured hand span, so the ROI grows
and shrinks automatically as the worker moves toward or away from the
camera — no per-station calibration.

### Stability

A single frame never writes to the spreadsheet, and never did — but the
displayed prediction is now an aggregate, not one frame's guess. Each
frame contributes its confidence as a vote; a category is shown as
`STABLE` only when it has won `STABLE_FRAME_COUNT` frames in a row, holds
at least 60% of the weighted vote, and clears `CLASSIFICATION_THRESHOLD`.
Below that the UI shows `STABILIZING 2/4` and, for weak predictions,
`LOW CONFIDENCE - CONFIRM MANUALLY`. Votes older than 2 seconds expire,
so the previous item can't bleed into the next one, and confirming or
rescanning clears the buffer outright.

The worker is still the only thing that writes: ENTER accepts, 1-6
override, U undoes. Nothing auto-commits.

### Option B: YOLO held-object detection (optional, later)

`roi_selector.py` already accepts a detector and scores its candidate
boxes against the hand — overlap first, then distance from the
fingertips, with a size penalty so a huge background shelf can't win by
being huge. Explicitly *not* "biggest" or "most central".

```bash
pip install ultralytics
python3 app.py --yolo yolov8n.pt
```

If no candidate is convincingly associated with the hand, it falls back
to the hand-relative ROI. Nothing else in the pipeline changes.

## The spreadsheet (`pantry_counts.xlsx`)

`excel_manager.py` creates and fills this workbook itself. Each day
starts fresh and earlier days are kept:

- **Summary** (first tab): one row per day, newest first, with a column
  per category and a Total, plus an "All days" row. Each date links to
  that day's tab. Rebuilt on every save.
- **One tab per day**, named `MM-DD-YYYY` (newest tab first, today's tab
  is gold). Every item logged is one row: #, Date, Time, Category,
  Status, How logged (AI guess confirmed / number key). Undo marks the
  row "Undone" (grey, struck through) instead of deleting it. A "Day
  Totals" table sits on the right.
- Aggie Source blue and gold headers, frozen header rows, set column
  widths, `m/d/yyyy` dates and `h:mm:ss AM/PM` times, fit-to-width
  printing.

Counts are always worked out from the item rows, so totals can't drift
from the log. Saves go to a temp file first; if Excel has the workbook
open (Windows locks it), the save fails with "Close the spreadsheet in
Excel, then retry" instead of crashing. One backup copy per day goes to
`backups/` before the first save of the day.

`create_sample_workbook.py` builds `demo_pantry_counts.xlsx` with five
days of made-up data for presentations. The old weekly-sheet sample
(`sample_pantry_workbook.xlsx`) is no longer used.

## Testing without a camera

```bash
# Build the demo workbook (made-up data)
python3 create_sample_workbook.py

# Test the spreadsheet layer alone (temp files only)
python3 test_excel_manager.py

# Test the controller (increment + undo) alone
python3 pantry_controller.py

# Test the mock classifier alone
python3 classifier.py

# Test all keyboard-shortcut logic headlessly (no camera, no display)
python3 test_app_logic.py

# Test ROI geometry, held-object selection, and stabilization
# (synthetic hand landmarks — no camera, no mediapipe needed)
python3 test_vision_logic.py

# Check whether hand tracking is available on this machine
python3 hand_tracker.py
```

## Training the real classifier (Phase 6/7)

1. Collect labeled images into `data/train/<class>/`, using the folder
   names from `classifier.CLASS_TO_DISPLAY` (`canned_goods`,
   `condiments_and_sauce`, `grains_and_pasta`, `snacks`, `hygiene`,
   `baking_mixes`). The easiest way to do this is the included capture
   tool, which uses the same scan box as the live app:

   ```bash
   python3 capture_training_images.py
   # uses the SAME hand-relative ROI as the live app, so training crops
   # match what the model will actually be asked to classify
   # hold an item in the box, press its category number (1-6) to save
   # a cropped photo, repeat with many different items/angles/lighting
   # per category, Q to quit
   ```

   Aim for at least 40-60 photos per category to start (more is
   better) — vary the specific item, angle, distance, and lighting
   within each category so the model learns the category, not one can.
   Capture in the **real pantry**, with real shelves and clutter behind
   you, not against a clean wall: the crop will always contain some
   background, and the model needs to learn to ignore it.

2. Optionally fold in real-world corrections collected during use —
   copy relevant images from `data/corrections/<class>/` into
   `data/train/<class>/`.
3. Run:
   ```bash
   python3 train_classifier.py --data data/train --epochs 10 --out models/pantry_classifier.pt
   ```
4. Restart `app.py` (or pass `--weights models/pantry_classifier.pt`
   explicitly) — it will detect the weights file and use the real
   model automatically, no code changes needed.

## Development phases (as built)

1. **Spreadsheet foundation** — `excel_manager.py` locates today's six
   Output rows and reads/writes them safely.
2. **Manual keyboard controls** — `pantry_controller.py` +
   number-key handling in `app.py`, working with zero AI involved.
3. **Undo + session logging** — `session_log.py`.
4. **Webcam feed** — `webcam.py`, background thread, live preview.
5. **Mock classifier** — `classifier.MockClassifier`, so the full UI
   loop could be built and tested before any real model existed.
6. **Real computer-vision model** — `classifier.MobileNetClassifier` +
   `train_classifier.py`.
7. **Correction-image collection** — `corrections.py`, plus a
   rate-limited classification interval in `webcam.py` to keep
   inference cheap on a laptop.
8. **Hand-relative ROI** — `hand_tracker.py` + `roi_selector.py`
   replace the fixed centre crop, so background stock stops
   influencing predictions.
9. **Prediction stabilization** — `prediction_buffer.py`, weighted
   confidence voting across frames instead of trusting one frame.

Manual entry into the real spreadsheet is the foundation this was
built on top of, per the spec — AI is layered on top to make it
faster, never a requirement to make it work at all.

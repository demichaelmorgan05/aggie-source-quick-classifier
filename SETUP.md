# Setup (Windows / PowerShell)

Everything in this folder must stay **in this folder**. The modules
import each other by name (`from classifier import ...`), which only
works when they sit side by side and you run from inside the folder.

## 1. Python version matters

MediaPipe (the hand tracker) does not publish wheels for the newest
Python releases. Use **Python 3.11 or 3.12**. On 3.13/3.14 the install
will fail and the app will silently fall back to the old fixed centre
box — it still runs, but you lose the whole point of the hand-relative
ROI.

Check what you have:

```powershell
py --list
```

## 2. Create a virtual environment and install

```powershell
cd "C:\path\to\pantry-classifier"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks the activate script:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

`torch` and `torchvision` are only needed once you train the real model.
To skip them for now (much faster install), comment out those two lines
in `requirements.txt` — the app uses `MockClassifier` automatically.

## 3. Check it works, without a camera

```powershell
python test_vision_logic.py     # ROI geometry + stabilization
python test_app_logic.py        # keyboard/spreadsheet/undo logic
python test_excel_manager.py    # daily sheets, Summary, undo, Excel-locked error
python hand_tracker.py          # is MediaPipe actually available?
```

`hand_tracker.py` printing `MediaPipeHandTracker (available=True)` is the
one that tells you hand tracking will work.

## 4. Run it

```powershell
python app.py --workbook pantry_counts.xlsx
```

Against the pantry's real workbook:

```powershell
python app.py --workbook "C:\path\to\Pantry Output Log.xlsx"
```

## 5. Confirm the ROI is actually following your hand

Look at the debug footer along the bottom of the window:

- `roi=hand` — hand tracking is live, the box is following you
- `roi=hold` — hand briefly lost, holding the last box (normal)
- `roi=fixed` — no hand detected, using the old centre box

If it reads `fixed` with your hand clearly in frame, MediaPipe did not
load. Re-run `python hand_tracker.py` and read the reason it prints.

Press `D` to toggle the landmark/FPS overlays off for a real shift.

## Folder layout

```
pantry-classifier/
  app.py                      UI + keyboard
  webcam.py                   capture -> detect -> ROI -> classify -> stabilize
  hand_tracker.py             MediaPipe Hands
  roi_selector.py             held-object ROI geometry
  prediction_buffer.py        multi-frame voting
  vision_config.py            every tunable
  tracker.py                  optional, not wired in
  debug_overlay.py            development overlays
  classifier.py               mock + MobileNetV3
  excel_manager.py            the only code that touches the workbook
  pantry_controller.py        confirm / undo
  session_log.py              audit log + undo stack
  corrections.py              saves overridden frames for retraining
  capture_training_images.py  build data/train/
  train_classifier.py         train the real model
  create_sample_workbook.py   regenerate the demo workbook
  test_*.py                   headless tests
  models/                     trained weights land here
  data/train/, data/corrections/
  logs/, backups/             created at runtime
```

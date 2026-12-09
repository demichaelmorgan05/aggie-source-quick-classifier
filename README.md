# Aggie Source Quick Classifier

**Hold a donated item up to a webcam, and the app names its food pantry category and logs it to the spreadsheet with one key press.**

Built as a senior design project at North Carolina A&T State University for the Aggie Source Rack & Food Pantry, where volunteers count every item handed out by hand during busy distribution hours.

![Pantry Home screen](docs/screenshots/home_screen.jpg)

## The problem

The pantry tracks what it gives out in an Excel workbook, one category at a time. During a rush, volunteers fall behind on tallies, and the counts the pantry reports become guesses. Barcode scanning doesn't fit, because many donated items are store brands, loose, or relabeled, and volunteers just want to hold the item up and move on.

## What it does

1. A volunteer opens **Pantry Home** and clicks **Start Scanning**.
2. They hold an item up to the webcam. Hand tracking draws a box around the held item, so the shelves in the background don't confuse the AI.
3. The AI names the category (Canned Goods, Condiments & Sauce, Grains & Pasta, Snacks, Hygiene, Baking Mixes) with a confidence bar.
4. **ENTER** logs it. If the guess is wrong, a number key **1-6** logs the right category instead, and the app learns from that correction right away.
5. Every item lands in a spreadsheet with a Summary tab and one tab per day.

| Confident guess | Not sure, volunteer picks | Logged |
|---|---|---|
| ![Scanner ready](docs/screenshots/scanner_ready.jpg) | ![Scanner not sure](docs/screenshots/scanner_not_sure.jpg) | ![Item logged](docs/screenshots/scanner_logged.jpg) |

The volunteer is always in control. Nothing is written without a key press, **U** undoes the last entry, and if the camera or AI is unavailable the number keys still work as a plain manual counter.

## How the AI works

The identifier is **zero-shot**: it needs no training run. It uses Google's **SigLIP 2** vision-language model (ViT-B/16, 256 px, through `open_clip`) and scores each camera crop against two things:

- **Text descriptions** of what belongs in each category (`pantry_prompts.py`), which carry 70% of the score.
- **Reference photos** of real pantry items, including every correction a volunteer makes, which carry the other 30%. A wrong guess fixed with a number key becomes a new reference photo immediately.

Getting here took several iterations, all documented in the project report: a random mock classifier to build the UI, a MobileNetV3 model trained on our own photos, a YOLO-World object detector, CLIP nearest-neighbor, and finally a comparison of 9 vision-language models.

| Approach | Accuracy on our labeled photos |
|---|---|
| CLIP ViT-B/32, nearest neighbor | 85% (69% on the strict check) |
| **SigLIP 2 ViT-B/16-256 + text descriptions** | **93.5% (115 of 123 photos)** |

When the model says it is at least 60% sure, it is right 97% of the time. Below that, the screen tells the volunteer to pick the category themselves.

![Accuracy check](docs/screenshots/accuracy_check.jpg)

### Speed

The camera, hand detection and classification each run on their own thread, and the image half of the model is saved as TorchScript so it loads in under a second. On a regular laptop CPU (no GPU):

- Window opens in about **1.3 s** (was 18-29 s)
- AI ready in about **4.4 s**
- Screen runs at about **29 fps** (was 11)

## The spreadsheet

![Spreadsheet summary tab](docs/screenshots/spreadsheet_summary.jpg)

`excel_manager.py` is the only code that touches the workbook. Each day gets its own tab listing every item (time, category, whether the AI guess was confirmed or a key was pressed). The Summary tab totals each day and links to it. Undo marks a row "Undone" instead of deleting it, so the record stays honest. If Excel has the file open, the app says "Close the spreadsheet in Excel, then retry" instead of crashing.

## Tech stack

- **Python 3.12**
- **SigLIP 2** via `open_clip_torch` and **PyTorch** (CPU) for item identification
- **MediaPipe Hands** for the held-item box
- **OpenCV** for the camera and scanner screen
- **Tkinter** for the Pantry Home dashboard
- **openpyxl** for the Excel workbook
- Optional: **YOLO-World** (`ultralytics`) to tighten the item box

## Run it yourself

Windows, Python 3.11 or 3.12 (MediaPipe has no wheels for newer versions yet).

```powershell
git clone https://github.com/demichaelmorgan05/aggie-source-quick-classifier.git
cd aggie-source-quick-classifier
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then double-click **`Pantry Home.bat`**, or run:

```powershell
python home_menu.py      # the dashboard
python app.py            # straight to the scanner
```

The first run downloads the SigLIP 2 model (about 1.5 GB) and then works offline. Model weights, training photos and the real pantry counts are not stored in this repository.

Optional item detector: `pip install ultralytics`, then `python make_pantry_detector.py` builds `models/pantry_world.pt`, which `Pantry App.bat` uses. Without it the app uses the hand-only box.

### Tests (no camera needed)

```powershell
python test_excel_manager.py
python test_app_logic.py
python test_vision_logic.py
```

### Keys

| Key | Action |
|---|---|
| ENTER | Log the AI's guess |
| 1-6 | Log that category (and teach the AI if it guessed wrong) |
| U | Undo the last entry |
| R | Rescan |
| D | Toggle the debug overlay |
| Q / Esc | Quit |

## Project layout

```
home_menu.py          Pantry Home dashboard (main launcher)
app.py                scanner screen and keyboard handling
webcam.py             capture / detect / classify threads
clip_classifier.py    SigLIP 2 zero-shot identifier that learns from corrections
pantry_prompts.py     text descriptions for each category
hand_tracker.py       MediaPipe Hands wrapper
roi_selector.py       turns the hand position into the held-item box
prediction_buffer.py  multi-frame voting so one bad frame can't decide
excel_manager.py      the only code that writes the workbook
pantry_controller.py  confirm and undo
evaluate_clip.py      accuracy check on labeled photos
docs/                 screenshots and the original technical notes
```

More detail on every module is in [docs/TECHNICAL_NOTES.md](docs/TECHNICAL_NOTES.md) and [SETUP.md](SETUP.md).

## Team

Group 11, COMP 495 Senior Design Project I, North Carolina A&T State University, Fall 2026.

- **DeMichael Morgan**: point of contact, requirements engineering, home screen and spreadsheet, AI integration
- **Dakarai Lanes**: AI vision
- **Kadin Henningham**: AI training, then AI integration after the move to zero-shot
- **Noire Meyers**: research, app code, AI integration, requirements testing

Instructor: Dr. Tony Gwynn. Project advisor: Dr. Yuan.

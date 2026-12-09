"""
home_menu.py

The home screen for the Food Pantry Quick Classifier: one window with a
clearly labelled tile for every job, so nobody has to remember which
.bat file or script does what.

    Start Scanning      -> app.py (webcam + AI, logs to the workbook)
    Add Item Photos     -> capture_training_images.py (teach the AI)
    Check AI Accuracy   -> evaluate_clip.py, results shown in a window
    Open Spreadsheet    -> opens the workbook in Excel
    Activity Log        -> table of every +1 / undo from logs/session_log.csv, one day at a time
    How To Use          -> plain-language instructions and keys

The left side shows today's totals from the workbook and refreshes when
the scanner closes.

Run: python home_menu.py   (or double-click "Pantry Home.bat")
"""

from __future__ import annotations

import csv
import datetime
import os
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

HERE = Path(__file__).resolve().parent
# Always run the camera programs with python.exe (not pythonw.exe) so they
# behave exactly as when started from a .bat file.
PYTHON = str(Path(sys.executable).with_name("python.exe")) \
    if Path(sys.executable).name.lower() == "pythonw.exe" else sys.executable
ERROR_FILE = HERE / "logs" / "last_program_output.txt"
WORKBOOK = HERE / "pantry_counts.xlsx"
LOG_FILE = HERE / "logs" / "session_log.csv"

SCANNER_ARGS = ["app.py", "--workbook", str(WORKBOOK), "--yolo", str(HERE / "models" / "pantry_world.pt"),
                "--classifier", "auto", "--no-debug-overlay"]

CATEGORIES = ["Canned Goods", "Condiments and Sauce", "Grains and Pasta",
              "Snacks", "Hygiene", "Baking Mixes"]

# Look and feel
# Header colours match the Aggie Source logo (blue and gold)
HEADER = "#0B3F7E"
HEADER_TEXT = "#FFFFFF"
BG = "#F2F5F3"
CARD = "#FFFFFF"
CARD_HOVER = "#E8F3EC"
BORDER = "#D5DDD8"
TEXT = "#1F2A24"
MUTED = "#5F6B64"
FONT = "Segoe UI"

TILES = [
    # (title, description, accent colour, method name)
    ("Start Scanning", "Hold items up to the camera. The AI names the category, you press ENTER to log it.",
     "#1E8C4E", "start_scanning"),
    ("Add Item Photos", "Teach the AI new items. Hold one up and press its number key to save a photo.",
     "#2F6FB3", "add_photos"),
    ("Check AI Accuracy", "Test how often the AI gets your saved photos right. Takes about a minute.",
     "#7A4FB0", "check_accuracy"),
    ("Open Spreadsheet", "Open the counts in Excel: a Summary of every day, plus one tab per day listing each item.",
     "#C27C0E", "open_spreadsheet"),
    ("Activity Log", "See every item logged and every undo, newest first.",
     "#B5473A", "activity_log"),
    ("How To Use", "Step-by-step instructions and all the keyboard keys.",
     "#4A5A52", "how_to"),
]


def today_counts() -> dict:
    """Today's totals straight from the workbook; '?' if it can't be read."""
    try:
        from excel_manager import ExcelManager
        excel = ExcelManager(str(WORKBOOK))
        excel.load()
        from pantry_controller import PantryController
        return PantryController(excel).today_counts()
    except Exception:
        return {c: "?" for c in CATEGORIES}


class HomeMenu:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.scanner: subprocess.Popen | None = None
        root.title("Food Pantry Quick Classifier - Home")
        root.configure(bg=BG)
        icon = HERE / "assets" / "pantry_icon.ico"
        if icon.exists():
            root.iconbitmap(default=str(icon))  # also used by every pop-up window
        root.geometry("1220x720")
        root.minsize(1100, 660)

        self._build_header()
        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=24, pady=20)
        self._build_today_panel(body)
        self._build_tiles(body)
        self._build_status_bar()
        self.refresh_counts()

    # ------------------------------------------------------------ layout
    def _build_header(self):
        bar = tk.Frame(self.root, bg=HEADER, height=80)
        bar.pack(fill="x")
        bar.pack_propagate(False)
        self._logo = None
        logo_file = HERE / "assets" / "pantry_logo.png"
        if logo_file.exists():
            try:
                from PIL import Image, ImageTk
                img = Image.open(logo_file).resize((58, 58), Image.LANCZOS)
                self._logo = ImageTk.PhotoImage(img)
                tk.Label(bar, image=self._logo, bg=HEADER).pack(side="left", padx=(18, 0))
            except Exception:
                self._logo = None
        titles = tk.Frame(bar, bg=HEADER)
        titles.pack(side="left", padx=14)
        tk.Label(titles, text="Food Pantry Quick Classifier", bg=HEADER, fg=HEADER_TEXT,
                 font=(FONT, 19, "bold")).pack(anchor="w")
        tk.Label(titles, text="Aggie Source Rack & Food Pantry", bg=HEADER, fg="#F6C141",
                 font=(FONT, 10, "bold")).pack(anchor="w")
        tk.Label(bar, text=datetime.date.today().strftime("%A, %B %d, %Y"), bg=HEADER,
                 fg="#D6E2F2", font=(FONT, 12)).pack(side="right", padx=24)

    def _build_today_panel(self, parent):
        panel = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        panel.pack(side="left", fill="y", padx=(0, 20))
        tk.Label(panel, text="Today's Totals", bg=CARD, fg=TEXT,
                 font=(FONT, 15, "bold")).pack(anchor="w", padx=18, pady=(16, 2))
        tk.Label(panel, text="Items logged in the spreadsheet today", bg=CARD, fg=MUTED,
                 font=(FONT, 9)).pack(anchor="w", padx=18, pady=(0, 10))
        self.count_labels = {}
        for i, cat in enumerate(CATEGORIES, start=1):
            row = tk.Frame(panel, bg=CARD)
            row.pack(fill="x", padx=18, pady=5)
            tk.Label(row, text=str(i), bg="#E4ECE7", fg=TEXT, width=2,
                     font=(FONT, 10, "bold")).pack(side="left")
            tk.Label(row, text=cat, bg=CARD, fg=TEXT, font=(FONT, 11)).pack(side="left", padx=10)
            lbl = tk.Label(row, text="-", bg=CARD, fg=TEXT, font=(FONT, 13, "bold"), width=4, anchor="e")
            lbl.pack(side="right")
            self.count_labels[cat] = lbl
        tk.Frame(panel, bg=BORDER, height=1).pack(fill="x", padx=18, pady=10)
        total_row = tk.Frame(panel, bg=CARD)
        total_row.pack(fill="x", padx=18)
        tk.Label(total_row, text="Total", bg=CARD, fg=TEXT, font=(FONT, 12, "bold")).pack(side="left")
        self.total_label = tk.Label(total_row, text="-", bg=CARD, fg=HEADER, font=(FONT, 16, "bold"))
        self.total_label.pack(side="right")
        refresh = tk.Label(panel, text="Refresh", bg=CARD, fg="#2F6FB3", cursor="hand2",
                           font=(FONT, 10, "underline"))
        refresh.pack(anchor="w", padx=18, pady=(14, 16))
        refresh.bind("<Button-1>", lambda e: self.refresh_counts())

    def _build_tiles(self, parent):
        grid = tk.Frame(parent, bg=BG)
        grid.pack(side="left", fill="both", expand=True)
        for c in range(3):
            grid.columnconfigure(c, weight=1, uniform="tile")
        for r in range(2):
            grid.rowconfigure(r, weight=1, uniform="tile")
        for i, (title, desc, accent, method) in enumerate(TILES):
            self._tile(grid, title, desc, accent, getattr(self, method)).grid(
                row=i // 3, column=i % 3, sticky="nsew", padx=8, pady=8)

    def _tile(self, parent, title, desc, accent, command):
        tile = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1, cursor="hand2")
        stripe = tk.Frame(tile, bg=accent, height=8)
        stripe.pack(fill="x")
        t = tk.Label(tile, text=title, bg=CARD, fg=accent, font=(FONT, 14, "bold"), anchor="w", justify="left")
        t.pack(fill="x", padx=18, pady=(18, 6))
        d = tk.Label(tile, text=desc, bg=CARD, fg=MUTED, font=(FONT, 10), justify="left", anchor="nw",
                     wraplength=200)
        d.pack(fill="both", expand=True, padx=18)
        tile.bind("<Configure>", lambda e: (d.configure(wraplength=max(120, e.width - 40)),
                                            t.configure(wraplength=max(120, e.width - 40))), add="+")
        go = tk.Label(tile, text="Open  >", bg=accent, fg="#FFFFFF", font=(FONT, 10, "bold"),
                      padx=14, pady=6)
        go.pack(anchor="e", padx=16, pady=16)
        widgets = (tile, t, d)

        def enter(_):
            for w in widgets:
                w.configure(bg=CARD_HOVER)

        def leave(_):
            for w in widgets:
                w.configure(bg=CARD)

        for w in (tile, stripe, t, d, go):
            w.bind("<Button-1>", lambda e: command())
            w.bind("<Enter>", enter)
            w.bind("<Leave>", leave)
        return tile

    def _build_status_bar(self):
        self.status = tk.Label(self.root, text="Ready. Click a tile to begin.", bg="#E4ECE7", fg=TEXT,
                               anchor="w", font=(FONT, 10), padx=16, pady=6)
        self.status.pack(fill="x", side="bottom")

    # ------------------------------------------------------------ helpers
    def set_status(self, text):
        self.status.configure(text=text)

    def refresh_counts(self):
        counts = today_counts()
        total = 0
        for cat, lbl in self.count_labels.items():
            n = counts.get(cat, "?")
            lbl.configure(text=str(n))
            if isinstance(n, int):
                total += n
        self.total_label.configure(text=str(total))

    def _run_window_program(self, args, running_text, done_text):
        """Start a camera program and refresh totals when it closes."""
        if self.scanner is not None and self.scanner.poll() is None:
            messagebox.showinfo("Already open", "The camera window is already open.\n"
                                "Close it (press Q) before starting another one.")
            return
        ERROR_FILE.parent.mkdir(exist_ok=True)
        self._out = open(ERROR_FILE, "w", encoding="utf-8", errors="replace")
        self.scanner = subprocess.Popen([PYTHON, *args], cwd=HERE, stdout=self._out,
                                        stderr=subprocess.STDOUT,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.set_status(running_text)
        self._watch(done_text)

    def _watch(self, done_text):
        if self.scanner is not None and self.scanner.poll() is None:
            self.root.after(1000, lambda: self._watch(done_text))
            return
        self._out.close()
        self.refresh_counts()
        code = self.scanner.returncode if self.scanner else 0
        if code not in (0, None):
            tail = ERROR_FILE.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-12:]
            self.set_status("The camera program stopped with an error.")
            messagebox.showerror("Something went wrong",
                                 "The camera program closed with an error:\n\n" + "\n".join(tail) +
                                 f"\n\nFull details: {ERROR_FILE}")
            return
        self.set_status(done_text)

    def _text_window(self, title, width=90, height=28):
        win = tk.Toplevel(self.root)
        win.title(title)
        win.configure(bg=BG)
        text = tk.Text(win, width=width, height=height, font=("Consolas", 10), bg=CARD, fg=TEXT,
                       relief="flat", padx=12, pady=10, wrap="word")
        text.pack(fill="both", expand=True, padx=12, pady=12)
        return win, text

    # ------------------------------------------------------------ tile actions
    def start_scanning(self):
        self._run_window_program(SCANNER_ARGS,
                                 "Scanner is open. Press Q in the camera window when you are done.",
                                 "Scanner closed. Today's totals are updated.")

    def add_photos(self):
        self._run_window_program(["capture_training_images.py"],
                                 "Photo capture is open. Hold up an item and press its number (1-6). Q to finish.",
                                 "Photo capture closed. The scanner will use the new photos next time it starts.")

    def check_accuracy(self):
        win, text = self._text_window("Check AI Accuracy")
        text.insert("end", "Checking how well the AI identifies your saved photos...\n"
                           "This takes about a minute. You can keep using the home screen.\n\n")
        self.set_status("Checking AI accuracy...")

        def run():
            for label, args in (("Normal check", []),
                                ("Stricter check (hides near-identical photos)", ["--skip-neighbors", "3"])):
                self.root.after(0, text.insert, "end", f"===== {label} =====\n")
                proc = subprocess.Popen([PYTHON, "evaluate_clip.py", *args], cwd=HERE,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                for line in proc.stdout:
                    self.root.after(0, lambda l=line: (text.insert("end", l), text.see("end")))
                proc.wait()
                self.root.after(0, text.insert, "end", "\n")
            self.root.after(0, self.set_status, "Accuracy check finished.")

        threading.Thread(target=run, daemon=True).start()

    def open_spreadsheet(self):
        if not WORKBOOK.exists():
            # First run: make the (empty, formatted) workbook so there is
            # something to open.
            try:
                from excel_manager import ExcelManager
                ExcelManager(str(WORKBOOK), make_backup=False).load().save_workbook()
            except Exception:
                pass
        if not WORKBOOK.exists():
            messagebox.showerror("Spreadsheet not found", f"Could not find:\n{WORKBOOK}")
            return
        os.startfile(WORKBOOK)  # opens in Excel
        self.set_status("Spreadsheet opened in Excel. Close it before scanning, or items can't be saved.")

    def activity_log(self):
        win = tk.Toplevel(self.root)
        win.title("Activity Log")
        win.geometry("780x500")
        win.configure(bg=BG)
        tk.Label(win, text="Activity Log", bg=BG, fg=TEXT, font=(FONT, 15, "bold")).pack(anchor="w", padx=16, pady=(12, 0))
        tk.Label(win, text="Every item logged or undone, newest first. Each day starts fresh.", bg=BG, fg=MUTED,
                 font=(FONT, 10)).pack(anchor="w", padx=16, pady=(0, 6))

        rows = []
        if LOG_FILE.exists():
            with open(LOG_FILE, newline="") as f:
                rows = list(csv.DictReader(f))
        today = datetime.date.today().isoformat()
        days = sorted({r.get("date") for r in rows if r.get("date")} | {today}, reverse=True)

        def label(iso):
            d = datetime.date.fromisoformat(iso)
            text = f"{d:%A}, {d:%B} {d.day}, {d.year}"
            return f"Today ({text})" if iso == today else text
        labels = {label(d): d for d in days}

        picker_row = tk.Frame(win, bg=BG)
        picker_row.pack(fill="x", padx=16, pady=(0, 8))
        tk.Label(picker_row, text="Day:", bg=BG, fg=TEXT, font=(FONT, 10, "bold")).pack(side="left")
        choice = tk.StringVar(value=label(today))
        picker = ttk.Combobox(picker_row, textvariable=choice, values=list(labels), state="readonly",
                              width=36, font=(FONT, 10))
        picker.pack(side="left", padx=8)
        summary = tk.Label(picker_row, text="", bg=BG, fg=MUTED, font=(FONT, 10))
        summary.pack(side="left", padx=8)

        cols = ("time", "category", "action", "count", "how")
        heads = ("Time", "Category", "Action", "Day count after", "How it was logged")
        tree = ttk.Treeview(win, columns=cols, show="headings")
        for c, h, wdt in zip(cols, heads, (100, 190, 80, 110, 180)):
            tree.heading(c, text=h)
            tree.column(c, width=wdt, anchor="w")
        scroll = ttk.Scrollbar(win, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y", padx=(0, 12), pady=(0, 12))
        tree.pack(fill="both", expand=True, padx=(12, 0), pady=(0, 12))

        how = {"AI_CONFIRMED": "AI guess, confirmed", "MANUAL": "Number key", "UNDO": "Undo"}

        def show(_=None):
            day = labels[choice.get()]
            tree.delete(*tree.get_children())
            day_rows = [r for r in rows if r.get("date") == day]
            added = sum(1 for r in day_rows if r.get("action") == "+1")
            undone = sum(1 for r in day_rows if r.get("action") == "UNDO")
            summary.configure(text=f"{added - undone} items counted ({undone} undone)" if day_rows else "")
            if not day_rows:
                tree.insert("", "end", values=("", "Nothing logged this day", "", "", ""))
            for r in reversed(day_rows):
                action = "Added 1" if r.get("action") == "+1" else ("Undone" if r.get("action") == "UNDO" else r.get("action"))
                try:
                    t = datetime.datetime.strptime(r.get("timestamp", ""), "%H:%M:%S").strftime("%I:%M:%S %p").lstrip("0")
                except ValueError:
                    t = r.get("timestamp", "")
                tree.insert("", "end", values=(t, r.get("category", ""), action,
                                               r.get("new_value", ""), how.get(r.get("source"), r.get("source", ""))))

        picker.bind("<<ComboboxSelected>>", show)
        show()

    def how_to(self):
        win, text = self._text_window("How To Use", width=72, height=30)
        text.configure(font=(FONT, 11), tabs=("80p",))
        text.tag_configure("head", font=(FONT, 12, "bold"), foreground=HEADER)
        for line in HOW_TO.splitlines(keepends=True):
            text.insert("end", line, "head" if line.strip().isupper() else ())
        text.configure(state="disabled")


HOW_TO = """LOGGING ITEMS
1. Click "Start Scanning". A camera window opens.
2. Hold one item up in front of the camera, inside the box.
3. The AI shows its guess at the bottom with how sure it is.
   - Green "Press ENTER to log it": press ENTER.
   - Amber "Hold it still": wait a moment.
   - Orange "Not sure": press the right number key yourself.
4. A green "LOGGED +1" banner confirms it went into the spreadsheet.
5. Logged the wrong thing? Press U to undo.
6. Press Q to close the camera window. Totals on the home screen update.

KEYS IN THE CAMERA WINDOW
  ENTER\tLog the AI's guess
  1\tCanned Goods
  2\tCondiments and Sauce
  3\tGrains and Pasta
  4\tSnacks
  5\tHygiene
  6\tBaking Mixes
  U\tUndo the last item
  R\tRescan (clear the guess, nothing is logged)
  D\tShow or hide technical details
  Q\tClose the camera window

TEACHING THE AI
If the AI keeps getting an item wrong, press the right number key while
scanning. It saves that picture and learns from it right away.
To add lots of photos at once, use "Add Item Photos": hold an item up and
press its number key. Different items work better than many photos of one.
"""


def main():
    os.chdir(HERE)
    try:  # crisp text on high-DPI laptop screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    sys.path.insert(0, str(HERE))
    import window_icon
    window_icon.use_own_taskbar_icon()
    root = tk.Tk()
    HomeMenu(root)
    root.mainloop()


if __name__ == "__main__":
    main()

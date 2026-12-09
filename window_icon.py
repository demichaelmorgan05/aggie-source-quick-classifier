"""
window_icon.py

Puts the pantry logo (assets/pantry_icon.ico) on the app's windows and
taskbar buttons on Windows. Does nothing on other systems or if the icon
file is missing, so it can never stop the app from starting.
"""

from __future__ import annotations

import sys
from pathlib import Path

ICON_PATH = Path(__file__).resolve().parent / "assets" / "pantry_icon.ico"
APP_ID = "AggieSource.FoodPantryQuickClassifier"


def use_own_taskbar_icon():
    """Call once at startup, before any window is made, so Windows shows
    this app's icon on the taskbar instead of the Python icon."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    except Exception:
        pass


def set_opencv_window_icon(window_title: str):
    """Give an OpenCV window (found by its title) the pantry icon."""
    if sys.platform != "win32" or not ICON_PATH.exists():
        return
    try:
        import ctypes
        user32 = ctypes.windll.user32
        user32.FindWindowW.restype = ctypes.c_void_p
        user32.LoadImageW.restype = ctypes.c_void_p
        user32.SendMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
        hwnd = user32.FindWindowW(None, window_title)
        if not hwnd:
            return
        IMAGE_ICON, LR_LOADFROMFILE, WM_SETICON = 1, 0x10, 0x80
        big = user32.LoadImageW(None, str(ICON_PATH), IMAGE_ICON, 48, 48, LR_LOADFROMFILE)
        small = user32.LoadImageW(None, str(ICON_PATH), IMAGE_ICON, 16, 16, LR_LOADFROMFILE)
        if big:
            user32.SendMessageW(hwnd, WM_SETICON, 1, big)
        if small:
            user32.SendMessageW(hwnd, WM_SETICON, 0, small)
    except Exception:
        pass

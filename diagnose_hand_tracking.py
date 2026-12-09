"""
diagnose_hand_tracking.py

Standalone check: does MediaPipe actually detect YOUR hand on YOUR
camera? Bypasses app.py, webcam.py, and the ROI logic entirely, so if
something is broken here, the problem is hand detection itself — not
how the rest of the pipeline uses it.

Run:
    python diagnose_hand_tracking.py
    python diagnose_hand_tracking.py --camera 1   # if camera 0 is wrong

A window opens showing your raw camera feed. Put your hand in frame.

    - Landmarks + a bounding box drawn on your hand -> detection works.
      The problem is in roi_selector/webcam wiring, not detection.
    - Nothing drawn, ever -> detection itself is failing. Read the
      console output below for why.

Press Q to quit.
"""

import argparse
import sys
import time

import cv2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    print("=" * 60)
    print("STEP 1: Is mediapipe importable at all?")
    try:
        import mediapipe as mp
        print(f"  OK — mediapipe {mp.__version__} imported successfully.")
    except ImportError as exc:
        print(f"  FAILED: {exc}")
        print()
        print("  mediapipe is not installed in the Python environment you")
        print("  are running right now. Check:")
        print("    1. Are you inside the venv? (prompt should show (.venv))")
        print("    2. python -m pip show mediapipe")
        print("    3. If missing: pip install mediapipe")
        print("    4. If install fails outright: your Python version is")
        print("       probably too new (3.13/3.14). Use 3.11 or 3.12.")
        sys.exit(1)
    except Exception as exc:
        print(f"  FAILED to import for another reason: {exc}")
        sys.exit(1)

    print()
    print("STEP 2: Can a Hands model actually be constructed?")
    try:
        hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        print("  OK — Hands model constructed.")
    except Exception as exc:
        print(f"  FAILED: {exc}")
        print("  This usually means a broken/partial mediapipe install.")
        print("  Try: pip uninstall mediapipe -y && pip install mediapipe")
        sys.exit(1)

    print()
    print(f"STEP 3: Opening camera index {args.camera}...")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"  FAILED: could not open camera {args.camera}.")
        print("  Try a different --camera index (0, 1, 2...).")
        sys.exit(1)
    ok, frame = cap.read()
    if not ok:
        print("  FAILED: camera opened but would not return a frame.")
        sys.exit(1)
    h, w = frame.shape[:2]
    print(f"  OK — camera live at {w}x{h}.")

    print()
    print("STEP 4: Live detection. A window will open now.")
    print("  Hold your hand clearly in frame, good lighting, whole hand visible.")
    print("  Landmarks drawn on your hand = detection works.")
    print("  Nothing drawn after several seconds = detection is failing live")
    print("  even though the model loaded — see notes printed below.")
    print("  Press Q in the window to quit.")
    print("=" * 60)

    window = "HAND DETECTION DIAGNOSTIC - Q to quit"
    cv2.namedWindow(window)
    frame_count = 0
    detect_count = 0
    last_report = time.monotonic()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed mid-session.")
                break
            frame_count += 1

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)

            display = frame.copy()
            found = bool(results.multi_hand_landmarks)
            if found:
                detect_count += 1
                for hand_landmarks in results.multi_hand_landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(
                        display, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS
                    )
                status, color = "HAND DETECTED", (0, 220, 0)
            else:
                status, color = "NO HAND DETECTED", (0, 0, 255)

            cv2.putText(display, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            if frame_count:
                rate = detect_count / frame_count * 100
                cv2.putText(display, f"Detected on {rate:.0f}% of frames so far",
                            (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.imshow(window, display)

            now = time.monotonic()
            if now - last_report > 3.0:
                rate = detect_count / frame_count * 100 if frame_count else 0
                print(f"  ...{frame_count} frames processed, hand detected on {rate:.0f}% of them")
                last_report = now

            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                break
    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()

    print()
    print("=" * 60)
    if frame_count == 0:
        print("No frames were processed — camera issue, not detection.")
    elif detect_count == 0:
        print("RESULT: mediapipe loaded fine but never detected your hand.")
        print("Likely causes, in order of how often this is it:")
        print("  - Hand only partly in frame, or too close/far from the camera")
        print("  - Backlighting (window/light behind you) — the model needs")
        print("    to actually see the hand shape, not a silhouette")
        print("  - Camera driver returning a format OpenCV misreads (rare;")
        print("    try --camera with a different index)")
    else:
        rate = detect_count / frame_count * 100
        print(f"RESULT: detection works ({rate:.0f}% of frames). If the app's")
        print("box is still not moving, the bug is downstream of detection —")
        print("in roi_selector.py's smoothing/hold logic or how app.py reads")
        print("webcam.py's state. Let me know these numbers and I'll look there.")
    print("=" * 60)


if __name__ == "__main__":
    main()

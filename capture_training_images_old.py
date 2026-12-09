import cv2
from pathlib import Path
from datetime import datetime

OUT_DIR = Path("data/detector/raw_images")
OUT_DIR.mkdir(parents=True, exist_ok=True)

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open camera")

count = len(list(OUT_DIR.glob("*.jpg")))

print("DETECTOR IMAGE CAPTURE")
print("----------------------")
print("SPACE = save image")
print("Q     = quit")

while True:
    ok, frame = camera.read()

    if not ok:
        print("Camera read failed")
        break

    display = frame.copy()

    cv2.putText(
        display,
        f"Saved: {count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        display,
        "SPACE = SAVE    Q = QUIT",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    cv2.imshow("HELD ITEM DATASET CAPTURE", display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord(" "):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = OUT_DIR / f"held_{timestamp}.jpg"

        cv2.imwrite(str(filename), frame)

        count += 1
        print(f"Saved {filename}")

    elif key in (ord("q"), ord("Q"), 27):
        break

camera.release()
cv2.destroyAllWindows()
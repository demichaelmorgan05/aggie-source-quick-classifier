from pathlib import Path
from ultralytics import YOLO

Path("models").mkdir(exist_ok=True)

print("Loading YOLO-World...")
model = YOLO("yolov8s-world.pt")

pantry_objects = [
    "food package",
    "packaged food",
    "snack bag",
    "food bag",
    "food box",
    "cardboard food box",
    "can",
    "food can",
    "bottle",
    "sauce bottle",
    "jar",
    "pouch",
    "hygiene product",
    "toiletry product",
    "personal care product",
]

print("Setting pantry object vocabulary...")
model.set_classes(pantry_objects)

out = "models/pantry_world.pt"
model.save(out)

print(f"Saved pantry detector to: {out}")
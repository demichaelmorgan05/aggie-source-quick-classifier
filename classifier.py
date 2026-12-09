"""
classifier.py

Everything the rest of the app needs to know about the classifier is:

    result = classifier.classify(frame)
    result == {"category": "Canned Goods", "confidence": 0.93}

That's it. Two implementations behind that same interface:

    MockClassifier   — Phase 5. No ML dependencies at all. Useful for
                        building/testing the whole pipeline (spreadsheet,
                        keyboard shortcuts, undo, UI) before any model
                        exists, and as an automatic fallback if the real
                        model or its dependencies aren't available.

    MobileNetClassifier — Phase 6. Real transfer-learning model
                        (MobileNetV3-Small by default) for real-time
                        laptop inference. Only imports torch/torchvision
                        when actually constructed, so a machine without
                        them can still run in mock/manual mode.

get_classifier() picks the real one if a trained weights file exists and
torch/torchvision are installed, and quietly falls back to the mock
otherwise — the app should never crash for lack of a trained model.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

CATEGORIES = [
    "Canned Goods",
    "Condiments and Sauce",
    "Grains and Pasta",
    "Snacks",
    "Hygiene",
    "Baking Mixes",
]

# Internal (folder-safe) <-> display name mapping, used for the
# correction-image directories and for training.
CLASS_TO_DISPLAY = {
    "canned_goods": "Canned Goods",
    "condiments_and_sauce": "Condiments and Sauce",
    "grains_and_pasta": "Grains and Pasta",
    "snacks": "Snacks",
    "hygiene": "Hygiene",
    "baking_mixes": "Baking Mixes",
}
DISPLAY_TO_CLASS = {v: k for k, v in CLASS_TO_DISPLAY.items()}


class BaseClassifier:
    def classify(self, frame) -> dict:
        raise NotImplementedError


class MockClassifier(BaseClassifier):
    """
    Deterministic-ish stand-in for the real model. Used in Phase 5 to
    build and test the entire UI/spreadsheet pipeline before any model
    exists, and as a safe fallback afterward.

    Returns a random category with a plausible-looking confidence, so
    the UI, keyboard overrides, and low-confidence styling can all be
    exercised without a webcam or trained weights.
    """

    def __init__(self, seed: Optional[int] = None):
        self._rng = random.Random(seed)

    def classify(self, frame) -> dict:
        category = self._rng.choice(CATEGORIES)
        # Skew toward higher confidence most of the time, but
        # occasionally produce a low-confidence result so the
        # "LOW CONFIDENCE" UI path gets exercised too.
        if self._rng.random() < 0.15:
            confidence = self._rng.uniform(0.40, 0.65)
        else:
            confidence = self._rng.uniform(0.75, 0.98)
        return {"category": category, "confidence": round(confidence, 4)}


class MobileNetClassifier(BaseClassifier):
    """
    Real classifier: a MobileNetV3-Small backbone with its classifier
    head replaced/fine-tuned for the six pantry categories.

    Only imports torch/torchvision inside __init__, so importing this
    module never requires them — only actually constructing this class
    does.
    """

    def __init__(self, weights_path: str, device: Optional[str] = None, input_size: int = 224):
        import torch
        import torchvision
        from torchvision import transforms
        from torchvision.models import mobilenet_v3_small

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = mobilenet_v3_small(weights=None)
        num_classes = len(CATEGORIES)
        # mobilenet_v3_small's classifier is a small MLP; replace the
        # final linear layer to output our 6 classes.
        in_features = self.model.classifier[-1].in_features
        self.model.classifier[-1] = torch.nn.Linear(in_features, num_classes)

        state_dict = torch.load(weights_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # Index order must match the order classes were sorted into
        # during training (ImageFolder sorts class dirs alphabetically).
        self.class_order = sorted(CLASS_TO_DISPLAY.keys())

    def classify(self, frame) -> dict:
        """`frame` is a BGR numpy array straight from OpenCV (cv2.VideoCapture)."""
        torch = self._torch
        import cv2  # local import: only needed here, not for mock/manual mode

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            top_idx = int(torch.argmax(probs).item())
            confidence = float(probs[top_idx].item())

        class_key = self.class_order[top_idx]
        return {"category": CLASS_TO_DISPLAY[class_key], "confidence": round(confidence, 4)}


def get_classifier(weights_path: str = "models/pantry_classifier.pt", backend: str = "auto") -> BaseClassifier:
    """
    Preferred entry point. The app should never fail to start just
    because a model is missing — it falls back step by step:

        backend="auto"      CLIP -> trained MobileNet -> mock
        backend="clip"      CLIP -> mock
        backend="mobilenet" trained MobileNet -> mock
        backend="mock"      mock (random, for testing the UI only)

    CLIP (clip_classifier.py) needs no training run: it compares the
    held item against the labelled photos in data/train and
    data/corrections.
    """
    if backend == "mock":
        print("[classifier] Using MockClassifier (random predictions) as requested.")
        return MockClassifier()

    if backend in ("auto", "clip"):
        try:
            from clip_classifier import ClipClassifier
            clf = ClipClassifier()
            print("[classifier] Using CLIP/SigLIP classifier.")
            return clf
        except ImportError as exc:
            print(f"[classifier] CLIP unavailable ({exc}). Install it with: pip install open_clip_torch")
        except Exception as exc:
            print(f"[classifier] Failed to start CLIP classifier ({exc}).")
        if backend == "clip":
            print("[classifier] Falling back to MockClassifier — predictions will be RANDOM.")
            return MockClassifier()

    weights_file = Path(weights_path)
    if weights_file.exists():
        try:
            return MobileNetClassifier(str(weights_file))
        except ImportError:
            print(
                f"[classifier] torch/torchvision not installed — "
                f"falling back to MockClassifier. Install requirements.txt "
                f"to use the trained model at {weights_path}."
            )
        except Exception as exc:
            print(f"[classifier] Failed to load trained model ({exc}) — falling back to MockClassifier.")
    else:
        print(f"[classifier] No trained weights at {weights_path} — using MockClassifier.")
    print("[classifier] WARNING: predictions are RANDOM (mock classifier).")
    return MockClassifier()


if __name__ == "__main__":
    clf = get_classifier()
    # A blank frame stands in for a webcam frame in this smoke test.
    import numpy as np
    fake_frame = np.zeros((224, 224, 3), dtype="uint8")
    for _ in range(5):
        print(clf.classify(fake_frame))

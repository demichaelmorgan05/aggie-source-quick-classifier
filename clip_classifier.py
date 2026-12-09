"""
clip_classifier.py

Identifies the held item with a free, open-weight vision-language model
(CLIP or Google's SigLIP). No training run is needed.

How it works
------------
1. The model turns any image into an "embedding", a list of numbers that
   describes what is in it. It can do the same for a sentence, and a
   photo of a can of soup lands close to "a photo of a can of soup."
2. Text: pantry_prompts.py lists everyday items for each category
   ("a tube of toothpaste", "a box of cake mix", ...). A category's text
   score is how well the camera crop matches its 3 best-matching items.
   This alone recognises categories with no photos at all (Hygiene).
3. Photos (optional): every labelled photo in data/train/<class>/ and
   data/corrections/<class>/ is embedded once (cached on disk). A
   category's photo score is how close its 3 nearest photos are.
4. The two are blended. Categories with no photos use text only.
5. add_example() lets a keyboard correction become a new reference photo
   immediately, so the app improves during a shift with no retraining.

Models are loaded with open_clip and downloaded once from Hugging Face
on first use, then work offline. If open_clip is missing, the original
OpenAI CLIP ViT-B/32 file in weights/clip/ is used instead.

Same interface as every other classifier:
    classify(frame) -> {"category": "Canned Goods", "confidence": 0.93}
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Iterable, Optional

from classifier import BaseClassifier, CATEGORIES, CLASS_TO_DISPLAY
from pantry_prompts import TEMPLATES, ITEMS

HERE = Path(__file__).resolve().parent
DEFAULT_CLIP_WEIGHTS = HERE / "weights" / "clip" / "ViT-B-32.pt"  # legacy OpenAI CLIP file
DEFAULT_EXAMPLE_DIRS = (HERE / "data" / "train", HERE / "data" / "corrections")
MODELS_DIR = HERE / "models"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# open_clip (architecture, pretrained tag). See evaluate_models.py /
# the "Experiments and Status Log" note for how these were compared.
# Measured on Mikestop's CPU, 120 labelled photos, 2026-12-01:
#   key               ms/look  text-only  photos+text (strict test)
#   b32                  69      69%         72%   (original model)
#   siglip2-b16-256     140      93%         92%   <- default: best speed/accuracy
#   siglip2-so400m      592      96%         94%   most accurate, ~4x slower
MODEL_CHOICES = {
    "b32": ("ViT-B-32", "openai"),
    "b16": ("ViT-B-16", "dfn2b"),
    "siglip2-b16": ("ViT-B-16-SigLIP2", "webli"),
    "siglip2-b16-256": ("ViT-B-16-SigLIP2-256", "webli"),
    "mobileclip2-s2": ("MobileCLIP2-S2", "dfndr2b"),
    "mobileclip2-s4": ("MobileCLIP2-S4", "dfndr2b"),
    "l14": ("ViT-L-14", "dfn2b_s39b"),
    "siglip2-l16": ("ViT-L-16-SigLIP2-256", "webli"),
    "siglip2-so400m": ("ViT-SO400M-14-SigLIP2", "webli"),
}
DEFAULT_MODEL = "siglip2-b16-256"


class _OpenClipEncoder:
    def __init__(self, arch: str, pretrained: str, device: str):
        import open_clip
        import torch

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained, device=device)
        self.tokenizer = open_clip.get_tokenizer(arch)
        self.model.eval()
        self.device = device
        self.name = f"{arch}-{pretrained}"
        self.logit_scale = float(min(self.model.logit_scale.exp().item(), 100.0))
        self._torch = torch

    def images(self, pil_images):
        torch = self._torch
        batch = torch.stack([self.preprocess(im) for im in pil_images]).to(self.device)
        with torch.no_grad():
            e = self.model.encode_image(batch).float()
        return (e / e.norm(dim=-1, keepdim=True)).cpu()

    def texts(self, texts):
        torch = self._torch
        with torch.no_grad():
            e = self.model.encode_text(self.tokenizer(texts).to(self.device)).float()
        return (e / e.norm(dim=-1, keepdim=True)).cpu()


class _FastVisionEncoder:
    """Quick-start version of _OpenClipEncoder for the live scanner.

    Building the open_clip model from scratch takes ~15 s on the laptop,
    mostly creating a large text half the scanner never uses (the item
    descriptions are already cached as embeddings). So the first time,
    the image half is saved as one ready-to-run file
    (models/fast_vision_<model>.pt); later starts load just that in about
    a quarter of a second. The full model is only built again if new item
    descriptions need encoding (texts()), or to rebuild a missing file.

    Raises if the model's image preparation isn't the simple
    resize + normalise this class reproduces, so the caller can fall back.
    """

    def __init__(self, arch: str, pretrained: str, device: str):
        import json
        import torch

        if device != "cpu":
            raise RuntimeError("fast path is CPU-only")
        self._torch = torch
        self._arch, self._pretrained, self.device = arch, pretrained, device
        self.name = f"{arch}-{pretrained}"
        self._full: Optional[_OpenClipEncoder] = None
        model_file = MODELS_DIR / f"fast_vision_{self.name}.pt"
        meta_file = MODELS_DIR / f"fast_vision_{self.name}.json"

        if model_file.exists() and meta_file.exists():
            meta = json.loads(meta_file.read_text())
            self.visual = torch.jit.load(str(model_file), map_location="cpu").eval()
        else:
            meta = self._build(model_file, meta_file)
        self.logit_scale = meta["logit_scale"]
        self._size = tuple(meta["size"])
        self._mean = meta["mean"]
        self._std = meta["std"]

    # -- one-time build ------------------------------------------------
    def _build(self, model_file: Path, meta_file: Path) -> dict:
        import json
        import numpy as np
        from PIL import Image

        torch = self._torch
        full = self._full = _OpenClipEncoder(self._arch, self._pretrained, self.device)
        steps = getattr(full.preprocess, "transforms", [])
        names = [type(t).__name__ for t in steps]
        if not (names and names[0] == "Resize" and names[-1] == "Normalize"
                and isinstance(steps[0].size, (tuple, list))
                and set(names[1:-1]) <= {"MaybeConvertMode", "MaybeToTensor", "ToTensor", "_convert_to_rgb"}):
            raise RuntimeError(f"unsupported preprocessing {names}")
        meta = {"logit_scale": full.logit_scale, "size": list(steps[0].size),
                "mean": list(steps[-1].mean), "std": list(steps[-1].std)}
        self._size, self._mean, self._std = tuple(meta["size"]), meta["mean"], meta["std"]

        # Check our image preparation matches open_clip's exactly enough.
        test = Image.fromarray((np.random.default_rng(0).random((300, 220, 3)) * 255).astype("uint8"))
        if (self._prep([test]) - full.preprocess(test).unsqueeze(0)).abs().max().item() > 1e-3:
            raise RuntimeError("image preparation mismatch")

        example = torch.zeros(1, 3, *self._size)
        with torch.no_grad():
            self.visual = torch.jit.trace(full.model.visual, example).eval()
            if (self.visual(example) - full.model.encode_image(example)).abs().max().item() > 1e-3:
                raise RuntimeError("traced model mismatch")
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        torch.jit.save(self.visual, str(model_file))
        meta_file.write_text(json.dumps(meta))
        return meta

    # -- encoder interface -----------------------------------------------
    def _prep(self, pil_images):
        import numpy as np
        from PIL import Image

        torch = self._torch
        h, w = self._size
        arrs = [np.asarray(im.convert("RGB").resize((w, h), Image.BICUBIC), dtype=np.float32) / 255.0
                for im in pil_images]
        x = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2)
        mean = torch.tensor(self._mean).view(1, 3, 1, 1)
        std = torch.tensor(self._std).view(1, 3, 1, 1)
        return (x - mean) / std

    def images(self, pil_images):
        torch = self._torch
        with torch.no_grad():
            e = self.visual(self._prep(pil_images)).float()
        return (e / e.norm(dim=-1, keepdim=True)).cpu()

    def texts(self, texts):
        if self._full is None:
            self._full = _OpenClipEncoder(self._arch, self._pretrained, self.device)
        return self._full.texts(texts)


class _OpenAIClipEncoder:
    """Fallback: the original `clip` package with the local ViT-B/32 file."""

    def __init__(self, weights: Path, device: str):
        import clip
        import torch

        self._clip = clip
        self.model, self.preprocess = clip.load(str(weights), device=device)
        self.model.eval()
        self.device = device
        self.name = "ViT-B-32-openai"
        self.logit_scale = 100.0
        self._torch = torch

    def images(self, pil_images):
        torch = self._torch
        batch = torch.stack([self.preprocess(im) for im in pil_images]).to(self.device)
        with torch.no_grad():
            e = self.model.encode_image(batch).float()
        return (e / e.norm(dim=-1, keepdim=True)).cpu()

    def texts(self, texts):
        torch = self._torch
        with torch.no_grad():
            e = self.model.encode_text(self._clip.tokenize(texts).to(self.device)).float()
        return (e / e.norm(dim=-1, keepdim=True)).cpu()


class ClipClassifier(BaseClassifier):
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        example_dirs: Iterable[str | Path] = DEFAULT_EXAMPLE_DIRS,
        use_photos: bool = True,
        top_k: int = 3,
        sharpness: float = 60.0,
        text_weight: float = 0.7,
        text_top_k: Optional[int] = None,
        device: Optional[str] = None,
        verbose: bool = True,
    ):
        """
        model       key from MODEL_CHOICES
        use_photos  False = text descriptions only (no photos at all)
        top_k       how many best photos / items count towards a category
        sharpness   how strongly photo-score gaps turn into confidence
        text_weight share of the final score from text descriptions
        text_top_k  how many best-matching items count for a category's
                    text score (default: 1 for SigLIP, 3 for CLIP, which
                    is what tested best for each)
        """
        import torch

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            arch, pretrained = MODEL_CHOICES[model]
            try:
                self.encoder = _FastVisionEncoder(arch, pretrained, self.device)
            except ImportError:
                raise
            except Exception as exc:
                if verbose:
                    print(f"[clip] quick-start model unavailable ({exc}); loading the full model.")
                self.encoder = _OpenClipEncoder(arch, pretrained, self.device)
        except ImportError:
            if verbose:
                print("[clip] open_clip not installed - using the original CLIP ViT-B/32 file.")
            self.encoder = _OpenAIClipEncoder(DEFAULT_CLIP_WEIGHTS, self.device)
        self.top_k = top_k
        self.sharpness = sharpness
        self.text_weight = text_weight
        self.text_top_k = text_top_k or (1 if "SigLIP" in self.encoder.name else 3)
        self.verbose = verbose
        self.class_keys = list(CLASS_TO_DISPLAY.keys())  # order matches CATEGORIES
        self._lock = threading.Lock()

        self.item_embs = self._item_embeddings()

        self.cache_path = MODELS_DIR / f"clip_index_{self.encoder.name}.pt"
        if use_photos:
            self.embs, self.labels = self._build_index([Path(d) for d in example_dirs])
        else:
            self.embs, self.labels = self._empty()
        if self.verbose:
            counts = {CLASS_TO_DISPLAY[k]: int((self.labels == i).sum()) for i, k in enumerate(self.class_keys)}
            print(f"[clip] model {self.encoder.name}; reference photos per category: {counts}")

    # ------------------------------------------------------------------
    # Embedding helpers
    # ------------------------------------------------------------------

    def _item_embeddings(self):
        """One embedding per item in pantry_prompts.py (averaged over the
        sentence templates). Encoding ~400 sentences takes ~20 s on a
        laptop CPU, so the result is cached and only redone when the
        item list or templates change."""
        torch = self._torch
        key = repr((TEMPLATES, [ITEMS[k] for k in self.class_keys]))
        cache = MODELS_DIR / f"text_index_{self.encoder.name}.pt"
        try:
            saved = torch.load(cache, map_location="cpu")
            if saved.get("key") == key:
                return saved["embs"]
        except Exception:
            pass
        if self.verbose:
            print("[clip] encoding item descriptions (first run only)...")
        out = []
        for k in self.class_keys:
            sentences = [t.format(item) for item in ITEMS[k] for t in TEMPLATES]
            e = self.encoder.texts(sentences).reshape(len(ITEMS[k]), len(TEMPLATES), -1).mean(dim=1)
            out.append(e / e.norm(dim=-1, keepdim=True))
        try:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save({"key": key, "embs": out}, cache)
        except Exception:
            pass
        return out

    def _empty(self):
        torch = self._torch
        dim = self.item_embs[0].shape[1]
        return torch.zeros((0, dim)), torch.zeros((0,), dtype=torch.long)

    def _embed_bgr(self, frame):
        import cv2
        from PIL import Image

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.encoder.images([Image.fromarray(rgb)])[0]

    def _build_index(self, example_dirs):
        """Embed every labelled photo, reusing cached embeddings for
        files that haven't changed since the last run."""
        torch = self._torch
        from PIL import Image

        cache = {}
        if self.cache_path.exists():
            try:
                cache = torch.load(self.cache_path, map_location="cpu")
            except Exception:
                cache = {}

        files = []
        for root in example_dirs:
            for ci, key in enumerate(self.class_keys):
                folder = root / key
                if folder.is_dir():
                    files += [(p, ci) for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGE_EXTS]

        new_cache, todo = {}, []
        for path, ci in files:
            mtime = path.stat().st_mtime
            hit = cache.get(str(path))
            if hit is not None and hit["mtime"] == mtime:
                new_cache[str(path)] = hit
            else:
                todo.append((path, ci, mtime))

        if todo and self.verbose:
            print(f"[clip] embedding {len(todo)} new reference photo(s)...")
        for i in range(0, len(todo), 16):
            ims, keep = [], []
            for path, ci, mtime in todo[i:i + 16]:
                try:
                    ims.append(Image.open(path).convert("RGB"))
                    keep.append((path, ci, mtime))
                except Exception:
                    continue
            if ims:
                for (path, ci, mtime), e in zip(keep, self.encoder.images(ims)):
                    new_cache[str(path)] = {"mtime": mtime, "label": ci, "emb": e}

        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(new_cache, self.cache_path)
        except Exception:
            pass

        embs, labels = [], []
        for path, ci in files:
            hit = new_cache.get(str(path))
            if hit is not None:
                embs.append(hit["emb"])
                labels.append(ci)
        if embs:
            return torch.stack(embs), torch.tensor(labels)
        return self._empty()

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def text_probs(self, emb):
        torch = self._torch
        scores = torch.stack([
            (e @ emb).topk(min(self.text_top_k, len(e))).values.mean() for e in self.item_embs
        ])
        return torch.softmax(self.encoder.logit_scale * scores, dim=0)

    def scores_for_embedding(self, emb):
        """Per-category probabilities for one image embedding."""
        torch = self._torch
        n = len(self.class_keys)
        with self._lock:
            embs, labels = self.embs, self.labels

        text_probs = self.text_probs(emb)
        if len(embs) == 0:
            return text_probs

        sims = embs @ emb
        img_score = torch.full((n,), float("nan"))
        for ci in range(n):
            s = sims[labels == ci]
            if len(s):
                img_score[ci] = s.topk(min(self.top_k, len(s))).values.mean()
        have = ~torch.isnan(img_score)

        img_probs = torch.zeros(n)
        img_probs[have] = torch.softmax(self.sharpness * img_score[have], dim=0)
        probs = (1 - self.text_weight) * img_probs + self.text_weight * text_probs
        # Categories without photos can only be reached through text, so
        # they get their full text probability.
        probs[~have] = text_probs[~have]
        return probs / probs.sum()

    def classify(self, frame) -> dict:
        probs = self.scores_for_embedding(self._embed_bgr(frame))
        idx = int(probs.argmax())
        return {"category": CATEGORIES[idx], "confidence": round(float(probs[idx]), 4)}

    def add_example(self, frame, category: str):
        """Add a labelled crop to the reference set immediately (used when a
        worker corrects the AI with a number key)."""
        if frame is None or category not in CATEGORIES:
            return
        emb = self._embed_bgr(frame)
        ci = CATEGORIES.index(category)
        torch = self._torch
        with self._lock:
            self.embs = torch.cat([self.embs, emb.unsqueeze(0)])
            self.labels = torch.cat([self.labels, torch.tensor([ci])])

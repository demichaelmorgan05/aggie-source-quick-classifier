"""
evaluate_clip.py

Measures how well the CLIP classifier identifies your labelled photos,
with no camera needed. Uses leave-one-out: each photo is hidden from the
reference set and classified against all the others.

    python evaluate_clip.py
    python evaluate_clip.py --skip-neighbors 3   # stricter, see below

--skip-neighbors N also hides the N photos taken just before and after
the test photo in the same folder. Back-to-back webcam frames look almost
identical, so this gives a more honest number for a brand-new item.
"""

from __future__ import annotations

import argparse

from classifier import CATEGORIES
from clip_classifier import ClipClassifier


def main():
    parser = argparse.ArgumentParser(description="Leave-one-out accuracy for the CLIP classifier")
    parser.add_argument("--skip-neighbors", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--sharpness", type=float, default=60.0)
    parser.add_argument("--text-weight", type=float, default=0.7)
    parser.add_argument("--model", default=None, help="Model key from clip_classifier.MODEL_CHOICES")
    parser.add_argument("--text-only", action="store_true",
                        help="Ignore the photos as references; use only the text descriptions. "
                             "This is how the app does on items it has never seen.")
    parser.add_argument("--threshold", type=float, default=0.60,
                        help="Confidence the app treats as good (for the 'confident' column)")
    args = parser.parse_args()

    from clip_classifier import DEFAULT_MODEL
    clf = ClipClassifier(model=args.model or DEFAULT_MODEL, top_k=args.top_k,
                         sharpness=args.sharpness, text_weight=args.text_weight)
    torch = clf._torch
    embs, labels = clf.embs, clf.labels
    n_cls = len(CATEGORIES)
    if len(labels) == 0:
        print("No labelled photos found in data/train or data/corrections.")
        return

    confusion = torch.zeros((n_cls, n_cls), dtype=torch.long)
    confident = confident_right = 0
    for i in range(len(labels)):
        # Temporarily hide the test photo (and optionally its neighbours).
        mask = torch.ones(len(labels), dtype=torch.bool)
        same = (labels == labels[i]).nonzero().flatten().tolist()
        pos = same.index(i)
        for j in same[max(0, pos - args.skip_neighbors): pos + args.skip_neighbors + 1]:
            mask[j] = False
        if args.text_only:
            clf.embs, clf.labels = embs[:0], labels[:0]
        else:
            clf.embs, clf.labels = embs[mask], labels[mask]
        probs = clf.scores_for_embedding(embs[i])
        pred = int(probs.argmax())
        confusion[labels[i], pred] += 1
        if probs[pred] >= args.threshold:
            confident += 1
            confident_right += int(pred == labels[i])
    clf.embs, clf.labels = embs, labels

    total = int(confusion.sum())
    correct = int(confusion.trace())
    print(f"\nOverall accuracy: {correct}/{total} = {correct / total:.1%}")
    if confident:
        print(f"Confident (>= {args.threshold:.2f}): {confident}/{total} photos, "
              f"{confident_right / confident:.1%} of those correct")
    print("\nPer category:")
    for ci, name in enumerate(CATEGORIES):
        row = int(confusion[ci].sum())
        if row:
            print(f"  {name:22s} {int(confusion[ci, ci]):3d}/{row:<3d} {confusion[ci, ci].item() / row:6.1%}")
        else:
            print(f"  {name:22s}   no photos (text descriptions only)")

    short = [c.split()[0][:8] for c in CATEGORIES]
    print("\nConfusion (rows = true, columns = predicted):")
    print(" " * 10 + "".join(f"{s:>9s}" for s in short))
    for ci, s in enumerate(short):
        print(f"{s:>10s}" + "".join(f"{int(v):9d}" for v in confusion[ci]))


if __name__ == "__main__":
    main()

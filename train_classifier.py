"""
train_classifier.py

Phase 6/7: trains the real classifier once you have labeled images.

This is a standalone script, run occasionally by whoever maintains the
system — NOT something app.py calls at runtime. The live app only ever
loads a finished weights file (models/pantry_classifier.pt).

Expected data layout (standard torchvision ImageFolder format):

    data/train/canned_goods/*.jpg
    data/train/condiments_and_sauce/*.jpg
    data/train/grains_and_pasta/*.jpg
    data/train/snacks/*.jpg
    data/train/hygiene/*.jpg
    data/train/baking_mixes/*.jpg

data/corrections/<class>/ (produced automatically during real use, see
corrections.py) can be merged into data/train/<class>/ before a retrain
to fold in real-world mistakes the model made.

Usage:
    python3 train_classifier.py --data data/train --epochs 10 \\
        --out models/pantry_classifier.pt

Requires torch + torchvision (see requirements.txt). Not needed at all
for Phases 1-5, which run on the mock classifier.
"""

from __future__ import annotations

import argparse


def main():
    parser = argparse.ArgumentParser(description="Train the pantry item classifier")
    parser.add_argument("--data", default="data/train", help="ImageFolder-style training directory")
    parser.add_argument("--out", default="models/pantry_classifier.pt", help="Where to save trained weights")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--input-size", type=int, default=224)
    args = parser.parse_args()

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, random_split
    from torchvision import datasets, transforms
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on {device}")

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(args.input_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    full_dataset = datasets.ImageFolder(args.data, transform=train_transform)
    print(f"Found {len(full_dataset)} images across classes: {full_dataset.classes}")
    if full_dataset.classes != sorted(full_dataset.classes):
        raise RuntimeError("Unexpected class ordering from ImageFolder — this should not happen.")

    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    num_classes = len(full_dataset.classes)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_ds)

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        val_acc = correct / total if total else 0.0

        print(f"Epoch {epoch}/{args.epochs} - train_loss={train_loss:.4f} - val_acc={val_acc:.3f}")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), args.out)
            print(f"  Saved new best model to {args.out} (val_acc={val_acc:.3f})")

    print(f"Done. Best val_acc={best_val_acc:.3f}. Weights at {args.out}")


if __name__ == "__main__":
    main()

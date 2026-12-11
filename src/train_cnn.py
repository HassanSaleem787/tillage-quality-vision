"""
Optional deep-learning version: fine-tune a pretrained ResNet18 (PyTorch)
to classify tillage quality directly from the pixels.

Difference to train_classifier.py:
    - train_classifier.py: WE choose the features (residue %, clods, ...)
    - train_cnn.py:        the network LEARNS its own features

Needs:  pip install torch torchvision
Run:    python src/train_cnn.py --data data/synthetic --epochs 10
"""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="results/cnn_resnet18.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    # data augmentation: flips/rotations are fine because a top-down
    # soil image has no "up" direction
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.RandomRotation(90),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(), norm])
    test_tf = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(), norm])

    full = datasets.ImageFolder(args.data)          # class = folder name
    n_test = int(0.25 * len(full))
    train_idx, test_idx = random_split(range(len(full)), [len(full) - n_test, n_test])
    train_ds = torch.utils.data.Subset(datasets.ImageFolder(args.data, train_tf), train_idx.indices)
    test_ds = torch.utils.data.Subset(datasets.ImageFolder(args.data, test_tf), test_idx.indices)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=args.batch)

    # pretrained on ImageNet, replace last layer with 3 outputs
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(full.classes))
    model.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(x)

        model.eval()
        correct = 0
        with torch.no_grad():
            for x, y in test_dl:
                pred = model(x.to(device)).argmax(1).cpu()
                correct += (pred == y).sum().item()
        print(f"epoch {epoch:2d}  loss {total_loss / len(train_ds):.3f}  "
              f"test acc {correct / len(test_ds):.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "classes": full.classes}, args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

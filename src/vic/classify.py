"""Defect-type classification with a ResNet-18 written as a plain PyTorch training loop.

python -m vic.classify train --epochs 30          # from scratch (works offline)
python -m vic.classify train --pretrained        # ImageNet weights (needs internet, e.g. Colab)
python -m vic.classify evaluate
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from vic.config import CLASSES, FIGURES_DIR, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR, SEED

CLS_DIR = PROCESSED_DIR / "cls"
WEIGHTS = MODELS_DIR / "classifier.pt"
INPUT_SIZE = 128
# NEU images are grayscale stored as 3 identical channels, so one mean/std for all channels.
MEAN, STD = [0.5] * 3, [0.25] * 3


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def eval_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize(INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def train_transform() -> transforms.Compose:
    # Surface defects have no orientation, so flips and 90-degree turns keep the label.
    return transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.RandomResizedCrop(INPUT_SIZE, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomChoice([transforms.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def build_model(pretrained: bool = False) -> nn.Module:
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))  # new head for 6 defect classes
    return model


def loaders(batch_size: int, workers: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    def ds(split: str, tf: transforms.Compose) -> datasets.ImageFolder:
        d = datasets.ImageFolder(CLS_DIR / split, transform=tf)
        assert d.classes == sorted(CLASSES), d.classes
        return d

    g = torch.Generator().manual_seed(SEED)
    train = DataLoader(ds("train", train_transform()), batch_size, shuffle=True, num_workers=workers, generator=g)
    val = DataLoader(ds("val", eval_transform()), batch_size, num_workers=workers)
    test = DataLoader(ds("test", eval_transform()), batch_size, num_workers=workers)
    return train, val, test


# ImageFolder sorts class folders alphabetically; CLASSES is already in alphabetical order.
assert sorted(CLASSES) == CLASSES


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x).argmax(1).numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def train(epochs: int, lr: float, batch_size: int, pretrained: bool, workers: int) -> dict:
    seed_everything()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    train_dl, val_dl, _ = loaders(batch_size, workers)
    model = build_model(pretrained)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(train_dl))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_acc, history = -1.0, []
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for x, y in train_dl:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(y)
            n += len(y)
        y_val, p_val = predict_loader(model, val_dl)
        val_acc = float((y_val == p_val).mean())
        history.append({"epoch": epoch, "train_loss": round(total / n, 4), "val_acc": round(val_acc, 4)})
        print(f"epoch {epoch:2d}  loss {total / n:.4f}  val_acc {val_acc:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if val_acc > best_acc:  # model selection uses the validation split only, never the test split
            best_acc = val_acc
            torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "input_size": INPUT_SIZE}, WEIGHTS)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "classifier_history.json").write_text(json.dumps(history, indent=2))
    return {"best_val_acc": best_acc, "epochs": epochs, "pretrained": pretrained}


def load_classifier(path: Path = WEIGHTS) -> nn.Module:
    model = build_model(pretrained=False)
    if path.exists():
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict_image(model: nn.Module, image: Image.Image) -> dict[str, float]:
    x = eval_transform()(image.convert("RGB")).unsqueeze(0)
    probs = torch.softmax(model(x), dim=1)[0]
    return {c: round(float(p), 4) for c, p in zip(CLASSES, probs, strict=True)}


def evaluate(workers: int) -> dict:
    from sklearn.metrics import classification_report, confusion_matrix, f1_score

    _, _, test_dl = loaders(64, workers)
    model = load_classifier()
    y, p = predict_loader(model, test_dl)
    metrics = {
        "split": "test",
        "images": int(len(y)),
        "accuracy": round(float((y == p).mean()), 4),
        "macro_f1": round(float(f1_score(y, p, average="macro")), 4),
        "per_class": classification_report(y, p, target_names=CLASSES, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y, p).tolist(),
    }
    (REPORTS_DIR / "classification_metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_confusion(np.array(metrics["confusion_matrix"]))
    return {k: metrics[k] for k in ("images", "accuracy", "macro_f1", "confusion_matrix")}


def plot_confusion(cm: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("ResNet-18 on NEU-DET test split")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["train", "evaluate", "all"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.command in ("train", "all"):
        print(train(a.epochs, a.lr, a.batch_size, a.pretrained, a.workers))
    if a.command in ("evaluate", "all"):
        print(json.dumps(evaluate(a.workers), indent=2))


if __name__ == "__main__":
    main()

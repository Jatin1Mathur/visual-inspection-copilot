"""Grad-CAM for the ResNet-18 classifier, written with forward/backward hooks.

Grad-CAM weights each feature map of the last conv block by the mean gradient of the class
score, so the heatmap shows which image regions drove the prediction.

    python -m vic.gradcam      # writes reports/figures/gradcam.png (one test image per class)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from vic.classify import eval_transform, load_classifier
from vic.config import CLASSES, FIGURES_DIR, PROCESSED_DIR


class GradCAM:
    def __init__(self, model: nn.Module, layer: nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        layer.register_forward_hook(self._save_activation)
        layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _m: nn.Module, _i: tuple, out: torch.Tensor) -> None:
        self.activations = out.detach()

    def _save_gradient(self, _m: nn.Module, _gi: tuple, grad_out: tuple) -> None:
        self.gradients = grad_out[0].detach()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(x)
        idx = int(logits.argmax(1)) if class_idx is None else class_idx
        logits[0, idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.numpy(), idx


def heatmap_for(model: nn.Module, image: Image.Image) -> tuple[np.ndarray, int]:
    cam = GradCAM(model, model.layer4)
    x = eval_transform()(image.convert("RGB")).unsqueeze(0)
    return cam(x)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model = load_classifier()
    fig, axes = plt.subplots(2, len(CLASSES), figsize=(2.2 * len(CLASSES), 4.8))
    for j, name in enumerate(CLASSES):
        path = sorted((PROCESSED_DIR / "cls" / "test" / name).glob("*.jpg"))[0]
        img = Image.open(path).convert("L")
        cam, pred = heatmap_for(model, img)
        small = np.asarray(img.resize(cam.shape[::-1]))
        axes[0, j].imshow(small, cmap="gray")
        axes[0, j].set_title(name.replace("_", " "), fontsize=9)
        axes[1, j].imshow(small, cmap="gray")
        axes[1, j].imshow(cam, cmap="jet", alpha=0.45)
        axes[1, j].set_title(f"pred: {CLASSES[pred].replace('_', ' ')}", fontsize=8)
        for ax in axes[:, j]:
            ax.axis("off")
    fig.suptitle("Grad-CAM: where the classifier looks (test images)")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "gradcam.png", dpi=130)
    print(FIGURES_DIR / "gradcam.png")


if __name__ == "__main__":
    main()

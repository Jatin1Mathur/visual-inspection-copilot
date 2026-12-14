"""Shared constants and paths."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
KNOWLEDGE_DIR = ROOT / "knowledge"

# Order matters: index i is the class id used by both models.
CLASSES: list[str] = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

IMAGE_SIZE = 200  # NEU-DET images are 200 x 200 grayscale (stored as 3-channel JPEG)
SEED = 42

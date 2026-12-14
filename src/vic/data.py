"""Dataset preparation: parse Pascal VOC annotations, split, and export YOLO format.

Run once after downloading NEU-DET into data/raw/{IMAGES,ANNOTATIONS}:

    python -m vic.data
"""

from __future__ import annotations

import csv
import random
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from vic.config import CLASS_TO_ID, CLASSES, PROCESSED_DIR, RAW_DIR, SEED

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Box:
    class_id: int
    xmin: float
    ymin: float
    xmax: float
    ymax: float


@dataclass(frozen=True)
class Sample:
    image: Path
    label: int  # image-level class (NEU images contain one defect type each)
    width: int
    height: int
    boxes: tuple[Box, ...]


def parse_voc(xml_path: Path, image_dir: Path) -> Sample:
    """Read one Pascal VOC file. Boxes are clipped to the image and degenerate boxes dropped."""
    root = ET.parse(xml_path).getroot()
    w = int(root.findtext("size/width"))
    h = int(root.findtext("size/height"))
    boxes = []
    for obj in root.iter("object"):
        name = obj.findtext("name").strip()
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0.0, min(x1, x2)), min(float(w), max(x1, x2))
        y1, y2 = max(0.0, min(y1, y2)), min(float(h), max(y1, y2))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        boxes.append(Box(CLASS_TO_ID[name], x1, y1, x2, y2))
    # The file name prefix is the image-level class, e.g. "rolled-in_scale_12.jpg".
    stem = xml_path.stem
    label_name = stem.rsplit("_", 1)[0]
    return Sample(image_dir / f"{stem}.jpg", CLASS_TO_ID[label_name], w, h, tuple(dict.fromkeys(boxes)))


def load_samples(raw_dir: Path = RAW_DIR) -> list[Sample]:
    ann_dir, img_dir = raw_dir / "ANNOTATIONS", raw_dir / "IMAGES"
    samples = [parse_voc(p, img_dir) for p in sorted(ann_dir.glob("*.xml"))]
    missing = [s.image for s in samples if not s.image.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[0]}")
    return samples


def stratified_split(
    samples: list[Sample], ratios: tuple[float, float, float] = (0.7, 0.15, 0.15), seed: int = SEED
) -> dict[str, list[Sample]]:
    """Per-class shuffle and split, so every split has the same class balance."""
    by_class: dict[int, list[Sample]] = defaultdict(list)
    for s in samples:
        by_class[s.label].append(s)
    rng = random.Random(seed)
    out: dict[str, list[Sample]] = {k: [] for k in SPLITS}
    for label in sorted(by_class):
        group = sorted(by_class[label], key=lambda s: s.image.name)
        rng.shuffle(group)
        n_train = round(len(group) * ratios[0])
        n_val = round(len(group) * ratios[1])
        out["train"] += group[:n_train]
        out["val"] += group[n_train : n_train + n_val]
        out["test"] += group[n_train + n_val :]
    return out


def to_yolo_lines(sample: Sample) -> list[str]:
    """YOLO format: class cx cy w h, all normalised to [0, 1]."""
    lines = []
    for b in sample.boxes:
        cx = (b.xmin + b.xmax) / 2 / sample.width
        cy = (b.ymin + b.ymax) / 2 / sample.height
        bw = (b.xmax - b.xmin) / sample.width
        bh = (b.ymax - b.ymin) / sample.height
        lines.append(f"{b.class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def export(splits: dict[str, list[Sample]], out_dir: Path = PROCESSED_DIR) -> Path:
    """Write the split manifest, an image-folder layout for classification and a YOLO dataset."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    yolo = out_dir / "yolo"
    rows = []
    for split, items in splits.items():
        (yolo / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo / "labels" / split).mkdir(parents=True, exist_ok=True)
        for s in items:
            cls_dir = out_dir / "cls" / split / CLASSES[s.label]
            cls_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s.image, cls_dir / s.image.name)
            shutil.copy2(s.image, yolo / "images" / split / s.image.name)
            label_file = yolo / "labels" / split / f"{s.image.stem}.txt"
            label_file.write_text("\n".join(to_yolo_lines(s)) + "\n")
            rows.append((s.image.name, split, CLASSES[s.label], len(s.boxes)))
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    yaml_path = yolo / "neu_det.yaml"
    yaml_path.write_text(
        f"path: {yolo.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n"
    )
    manifest = out_dir.parent / "split_manifest.csv"
    with manifest.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "split", "label", "n_boxes"])
        w.writerows(sorted(rows))
    return yaml_path


def main() -> None:
    samples = load_samples()
    splits = stratified_split(samples)
    yaml_path = export(splits)
    n_boxes = sum(len(s.boxes) for s in samples)
    print(f"{len(samples)} images, {n_boxes} boxes")
    for k, v in splits.items():
        print(f"  {k}: {len(v)} images")
    print(f"YOLO config: {yaml_path}")


if __name__ == "__main__":
    main()

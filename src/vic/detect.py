"""Defect localisation with YOLOv8: fine-tune, evaluate on the held-out test split, export to ONNX.

python -m vic.detect train --epochs 40 --imgsz 224
python -m vic.detect evaluate
python -m vic.detect export
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from vic.config import CLASSES, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR, SEED

DATA_YAML = PROCESSED_DIR / "yolo" / "neu_det.yaml"
RUN_DIR = MODELS_DIR / "yolo_runs"
BEST_PT = MODELS_DIR / "detector.pt"
BEST_ONNX = MODELS_DIR / "detector.onnx"


def train(epochs: int, imgsz: int, base: str, batch: int, device: str) -> Path:
    from ultralytics import YOLO

    model = YOLO(base)  # COCO-pretrained weights, fine-tuned on NEU-DET (transfer learning)
    model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        seed=SEED,
        deterministic=True,
        project=str(RUN_DIR),
        name="neu_det",
        exist_ok=True,
        patience=15,
        # Steel strips have no "up": vertical flips are valid augmentations; colour jitter is not.
        flipud=0.5,
        fliplr=0.5,
        hsv_h=0.0,
        hsv_s=0.0,
        plots=True,
        verbose=False,
    )
    best = RUN_DIR / "neu_det" / "weights" / "best.pt"
    BEST_PT.write_bytes(best.read_bytes())
    return BEST_PT


def evaluate(imgsz: int, device: str) -> dict:
    """mAP on the test split, which was never used for training or model selection."""
    from ultralytics import YOLO

    model = YOLO(str(BEST_PT))
    m = model.val(data=str(DATA_YAML), split="test", imgsz=imgsz, device=device, plots=False, verbose=False)
    per_class = {CLASSES[int(c)]: round(float(ap), 3) for c, ap in zip(m.box.ap_class_index, m.box.ap50, strict=True)}
    metrics = {
        "split": "test",
        "images": 270,
        "imgsz": imgsz,
        "mAP50": round(float(m.box.map50), 3),
        "mAP50_95": round(float(m.box.map), 3),
        "precision": round(float(m.box.mp), 3),
        "recall": round(float(m.box.mr), 3),
        "ap50_per_class": per_class,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "detection_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def export(imgsz: int) -> Path:
    from ultralytics import YOLO

    out = YOLO(str(BEST_PT)).export(format="onnx", imgsz=imgsz, simplify=True, dynamic=False)
    Path(out).replace(BEST_ONNX)
    return BEST_ONNX


def benchmark_onnx(imgsz: int, runs: int = 200) -> dict:
    """Median single-image latency of the ONNX model with ONNX Runtime on CPU."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(BEST_ONNX), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.random.default_rng(SEED).random((1, 3, imgsz, imgsz), dtype=np.float32)
    for _ in range(20):
        sess.run(None, {name: x})
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        sess.run(None, {name: x})
        times.append((time.perf_counter() - t) * 1000)
    result = {
        "runtime": f"onnxruntime {ort.__version__} CPUExecutionProvider",
        "imgsz": imgsz,
        "median_ms": round(statistics.median(times), 1),
        "p95_ms": round(float(np.percentile(times, 95)), 1),
    }
    path = REPORTS_DIR / "detection_metrics.json"
    metrics = json.loads(path.read_text()) if path.exists() else {}
    metrics["onnx_latency"] = result
    path.write_text(json.dumps(metrics, indent=2))
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["train", "evaluate", "export", "all"])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--base", default="yolov8n.pt")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.command in ("train", "all"):
        train(a.epochs, a.imgsz, a.base, a.batch, a.device)
    if a.command in ("evaluate", "all"):
        print(json.dumps(evaluate(a.imgsz, a.device), indent=2))
    if a.command in ("export", "all"):
        export(a.imgsz)
        print(json.dumps(benchmark_onnx(a.imgsz), indent=2))


if __name__ == "__main__":
    main()

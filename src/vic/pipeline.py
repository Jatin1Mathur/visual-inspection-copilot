"""End-to-end inspection: image -> defect type -> defect boxes -> graded, sourced report."""

from __future__ import annotations

import os
from functools import cached_property

from PIL import Image

from vic.config import CLASSES, MODELS_DIR
from vic.rag.report import Detection, InspectionReport, InspectionResult, build_report, make_writer
from vic.rag.retriever import Retriever, make_embedder


class Inspector:
    def __init__(
        self,
        embedder: str | None = None,
        writer: str | None = None,
        detector_path: str | None = None,
    ) -> None:
        self.embedder_spec = embedder or os.getenv("VIC_EMBEDDER", "tfidf")
        self.writer_spec = writer or os.getenv("VIC_WRITER", "template")
        self.detector_path = detector_path or os.getenv("VIC_DETECTOR", str(MODELS_DIR / "detector.onnx"))

    @cached_property
    def classifier(self):
        from vic.classify import load_classifier

        return load_classifier()

    @cached_property
    def detector(self):
        from ultralytics import YOLO

        if not os.path.exists(self.detector_path):
            return None
        return YOLO(self.detector_path, task="detect")

    @cached_property
    def retriever(self) -> Retriever:
        return Retriever(make_embedder(self.embedder_spec))

    @cached_property
    def writer(self):
        return make_writer(self.writer_spec)

    def classify(self, image: Image.Image) -> dict[str, float]:
        from vic.classify import predict_image

        return predict_image(self.classifier, image)

    def detect(self, image: Image.Image, conf: float = 0.25) -> list[Detection]:
        if self.detector is None:
            return []
        res = self.detector.predict(image.convert("RGB"), imgsz=224, conf=conf, verbose=False)[0]
        return [
            Detection(label=CLASSES[int(c)], confidence=round(float(p), 4), box=tuple(round(float(v), 1) for v in b))
            for b, c, p in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist(), strict=True)
        ]

    def inspect(self, image: Image.Image) -> tuple[dict[str, float], InspectionReport, InspectionResult]:
        probs = self.classify(image)
        defect = max(probs, key=probs.get)
        result = InspectionResult(
            defect_type=defect,
            confidence=probs[defect],
            detections=self.detect(image),
            image_width=image.width,
            image_height=image.height,
        )
        return probs, build_report(result, self.retriever, self.writer), result

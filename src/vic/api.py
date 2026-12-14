"""REST API: upload a strip image, get defect type, boxes and a graded report.

uvicorn vic.api:app --port 8000
"""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from vic import __version__
from vic.pipeline import Inspector
from vic.rag.report import Detection, InspectionReport

MAX_BYTES = 5 * 1024 * 1024
inspector = Inspector()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    inspector.retriever  # build the vector index once at start-up  # noqa: B018
    yield


app = FastAPI(title="Visual Inspection Copilot", version=__version__, lifespan=lifespan)


class InspectResponse(BaseModel):
    probabilities: dict[str, float]
    detections: list[Detection]
    report: InspectionReport


class AskRequest(BaseModel):
    question: str
    k: int = 3


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": __version__,
        "detector_loaded": inspector.detector is not None,
        "embedder": inspector.embedder_spec,
        "writer": inspector.writer_spec,
    }


@app.post("/inspect", response_model=InspectResponse)
async def inspect(file: Annotated[UploadFile, File()]) -> InspectResponse:
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image larger than 5 MB")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, ImportError) as e:
        # ImportError: Ultralytics patches Image.open to try HEIF decoding when the optional
        # pi-heif package is missing. Any decode failure is the client's bad file, not a 500.
        raise HTTPException(422, "file is not a readable image") from e
    probs, report, result = inspector.inspect(image)
    return InspectResponse(probabilities=probs, detections=result.detections, report=report)


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    """Search the inspection knowledge base (retrieval only, with scores and sources)."""
    if not req.question.strip():
        raise HTTPException(422, "question is empty")
    hits = inspector.retriever.search(req.question, k=max(1, min(req.k, 10)))
    return {"results": [{"source": c.id, "score": s, "text": c.text} for c, s in hits]}

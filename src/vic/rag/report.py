"""Turn model outputs into a graded inspection report, grounded in the knowledge base.

Severity is decided by fixed rules (from the inspection procedure), never by the LLM.
The LLM only writes the explanation, and only from retrieved context; every source it cites
is checked against the retrieved chunks.
"""

from __future__ import annotations

import os
import re
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from vic.rag.knowledge import Chunk
from vic.rag.retriever import Retriever

MIN_DET_CONF = 0.25
REVIEW_BELOW = 0.6
MAJOR_AREA = 0.10
CLUSTER_COUNT = 5


class Detection(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1)
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


class InspectionResult(BaseModel):
    defect_type: str
    confidence: float = Field(ge=0, le=1)
    detections: list[Detection] = []
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)


class Explanation(BaseModel):
    summary: str = Field(description="Two sentences for the inspector")
    likely_causes: list[str]
    corrective_actions: list[str]
    sources: list[str] = Field(description="ids of the context chunks used")


class InspectionReport(BaseModel):
    defect_type: str
    confidence: float
    defect_count: int
    affected_area_pct: float
    severity: Literal["none", "minor", "major"]
    needs_review: bool
    summary: str
    likely_causes: list[str]
    corrective_actions: list[str]
    sources: list[str]
    grounded: bool  # True if every cited source was actually retrieved
    writer: str


def affected_area(dets: list[Detection], w: int, h: int, grid: int = 100) -> float:
    """Union area of boxes as a fraction of the image (rasterised, so overlaps count once)."""
    import numpy as np

    mask = np.zeros((grid, grid), dtype=bool)
    for d in dets:
        x1, y1, x2, y2 = d.box
        c1, c2 = int(x1 / w * grid), int(np.ceil(x2 / w * grid))
        r1, r2 = int(y1 / h * grid), int(np.ceil(y2 / h * grid))
        mask[max(r1, 0) : min(r2, grid), max(c1, 0) : min(c2, grid)] = True
    return float(mask.mean())


def grade(result: InspectionResult) -> tuple[str, int, float, bool]:
    dets = [d for d in result.detections if d.confidence >= MIN_DET_CONF]
    area = affected_area(dets, result.image_width, result.image_height)
    if not dets:
        severity = "none"
    elif area >= MAJOR_AREA or len(dets) > CLUSTER_COUNT:
        severity = "major"
    else:
        severity = "minor"
    return severity, len(dets), area, result.confidence < REVIEW_BELOW


class Writer(Protocol):
    name: str

    def write(self, defect: str, severity: str, context: list[Chunk]) -> Explanation: ...


def _bullets(text: str) -> list[str]:
    return [ln[2:].strip() for ln in text.splitlines() if ln.startswith("- ")]


class TemplateWriter:
    """Offline, deterministic writer: copies the catalogue bullets. Used in CI and as a fallback."""

    name = "template"

    def write(self, defect: str, severity: str, context: list[Chunk]) -> Explanation:
        causes = [c for c in context if c.section == "Likely causes"]
        actions = [c for c in context if c.section == "Corrective actions"]
        used = causes[:1] + actions[:1]
        return Explanation(
            summary=f"{defect.replace('_', ' ').capitalize()} detected, graded {severity}. "
            "Causes and actions are taken from the defect catalogue.",
            likely_causes=_bullets(causes[0].text) if causes else [],
            corrective_actions=_bullets(actions[0].text) if actions else [],
            sources=[c.id for c in used],
        )


PROMPT = """You write short steel-surface inspection reports for shop-floor inspectors.
Use ONLY the context below. Do not add causes or actions that are not in the context.
In "sources", list the ids (in square brackets in the context) of every chunk you used.

Defect type: {defect}
Severity (already decided, do not change it): {severity}

Context:
{context}
"""


class OllamaWriter:
    """Local LLM via Ollama + LangChain, with Pydantic structured output."""

    def __init__(self, model: str = "llama3.2") -> None:
        from langchain_ollama import ChatOllama

        self.name = f"ollama:{model}"
        llm = ChatOllama(model=model, temperature=0, base_url=os.getenv("OLLAMA_HOST"))
        self._llm = llm.with_structured_output(Explanation)

    def write(self, defect: str, severity: str, context: list[Chunk]) -> Explanation:
        ctx = "\n\n".join(f"[{c.id}]\n{c.text}" for c in context)
        return self._llm.invoke(PROMPT.format(defect=defect, severity=severity, context=ctx))


def make_writer(spec: str) -> Writer:
    if spec == "template":
        return TemplateWriter()
    if spec.startswith("ollama:"):
        return OllamaWriter(spec.split(":", 1)[1])
    raise ValueError(f"unknown writer {spec!r}")


def retrieve_context(retriever: Retriever, defect: str) -> list[Chunk]:
    queries = [f"likely causes of {defect.replace('_', ' ')}", f"corrective actions for {defect.replace('_', ' ')}"]
    seen: dict[str, Chunk] = {}
    for q in queries:
        for chunk, _ in retriever.search(q, k=2, defect=defect):
            seen.setdefault(chunk.id, chunk)
    for chunk, _ in retriever.search("severity rules minor major cluster review", k=1):
        seen.setdefault(chunk.id, chunk)
    return list(seen.values())


def build_report(result: InspectionResult, retriever: Retriever, writer: Writer) -> InspectionReport:
    severity, count, area, review = grade(result)
    context = retrieve_context(retriever, result.defect_type)
    exp = writer.write(result.defect_type, severity, context)
    retrieved = {c.id for c in context}
    cited = [re.sub(r"^\[|\]$", "", s) for s in exp.sources]
    grounded = bool(cited) and all(s in retrieved for s in cited)
    return InspectionReport(
        defect_type=result.defect_type,
        confidence=round(result.confidence, 4),
        defect_count=count,
        affected_area_pct=round(area * 100, 1),
        severity=severity,
        needs_review=review,
        summary=exp.summary,
        likely_causes=exp.likely_causes,
        corrective_actions=exp.corrective_actions,
        sources=[s for s in cited if s in retrieved],
        grounded=grounded,
        writer=writer.name,
    )

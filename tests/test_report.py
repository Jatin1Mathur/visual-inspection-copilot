import pytest

from vic.rag.knowledge import Chunk
from vic.rag.report import (
    Detection,
    Explanation,
    InspectionResult,
    TemplateWriter,
    affected_area,
    build_report,
    grade,
)
from vic.rag.retriever import Retriever, TfidfEmbedder


@pytest.fixture(scope="module")
def retriever() -> Retriever:
    return Retriever(TfidfEmbedder())


def det(box, conf=0.9, label="inclusion"):
    return Detection(label=label, confidence=conf, box=box)


def result(dets, conf=0.95, defect="inclusion"):
    return InspectionResult(defect_type=defect, confidence=conf, detections=dets, image_width=200, image_height=200)


def test_area_counts_overlap_once():
    a = affected_area([det((0, 0, 100, 100)), det((0, 0, 100, 100))], 200, 200)
    assert a == pytest.approx(0.25)


def test_grading_rules():
    assert grade(result([]))[0] == "none"
    assert grade(result([det((0, 0, 20, 20))]))[0] == "minor"  # 1 % of the area
    assert grade(result([det((0, 0, 100, 100))]))[0] == "major"  # 25 % of the area
    six_small = [det((i * 30, 0, i * 30 + 5, 5)) for i in range(6)]
    assert grade(result(six_small))[0] == "major"  # cluster of more than five
    assert grade(result([det((0, 0, 100, 100), conf=0.1)]))[0] == "none"  # below detection threshold
    assert grade(result([], conf=0.5))[3] is True  # low classifier confidence -> needs review


def test_template_report_is_grounded(retriever):
    r = build_report(result([det((0, 0, 20, 20))]), retriever, TemplateWriter())
    assert r.grounded and r.sources
    assert all(s.startswith("defects/inclusion.md") for s in r.sources)
    assert any("caster" in c or "slag" in c for c in r.likely_causes)


class LyingWriter:
    name = "lying"

    def write(self, defect: str, severity: str, context: list[Chunk]) -> Explanation:
        return Explanation(summary="x", likely_causes=["aliens"], corrective_actions=[], sources=["[made/up.md#x]"])


def test_unretrieved_citations_are_rejected(retriever):
    r = build_report(result([]), retriever, LyingWriter())
    assert r.grounded is False
    assert r.sources == []

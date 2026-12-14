import json

import pytest

from vic.config import CLASSES, DATA_DIR
from vic.rag.knowledge import load_chunks
from vic.rag.retriever import Retriever, TfidfEmbedder


@pytest.fixture(scope="module")
def retriever() -> Retriever:
    return Retriever(TfidfEmbedder())


def test_every_class_has_a_catalogue_entry():
    defects = {c.defect for c in load_chunks() if c.defect}
    assert defects == set(CLASSES)


@pytest.mark.parametrize("defect", CLASSES)
def test_defect_filter_only_returns_that_defect(retriever, defect):
    hits = retriever.search("likely causes", k=3, defect=defect)
    assert hits and all(c.defect == defect for c, _ in hits)


def test_golden_set_hit_rate_gate(retriever):
    cases = [json.loads(ln) for ln in (DATA_DIR / "rag_golden.jsonl").read_text().splitlines() if ln.strip()]
    hits = sum(
        case["expected_source"] in [c.source for c, _ in retriever.search(case["question"], k=3)] for case in cases
    )
    assert hits / len(cases) >= 0.9

"""Retrieval evaluation on a labelled golden set: hit rate @k and mean reciprocal rank.

python -m vic.rag.evaluate --embedder tfidf
python -m vic.rag.evaluate --embedder ollama:nomic-embed-text
"""

from __future__ import annotations

import argparse
import json

from vic.config import DATA_DIR, REPORTS_DIR
from vic.rag.retriever import Retriever, make_embedder


def evaluate(embedder_spec: str, k: int = 3) -> dict:
    cases = [json.loads(ln) for ln in (DATA_DIR / "rag_golden.jsonl").read_text().splitlines() if ln.strip()]
    retriever = Retriever(make_embedder(embedder_spec))
    hits, rr, misses, hard_hits = 0, 0.0, [], 0
    for case in cases:
        sources = [c.source for c, _ in retriever.search(case["question"], k=k)]
        if case["expected_source"] in sources:
            hits += 1
            hard_hits += int(case.get("hard", False))
            rr += 1 / (sources.index(case["expected_source"]) + 1)
        else:
            misses.append({"id": case["id"], "got": sources})
    result = {
        "embedder": embedder_spec,
        "questions": len(cases),
        "chunks": len(retriever.chunks),
        f"hit_rate@{k}": round(hits / len(cases), 3),
        "mrr": round(rr / len(cases), 3),
        f"hard_paraphrase_hit_rate@{k}": round(hard_hits / max(1, sum(c.get("hard", False) for c in cases)), 3),
        "misses": misses,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    name = embedder_spec.replace(":", "_")
    (REPORTS_DIR / f"rag_metrics_{name}.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--embedder", default="tfidf")
    p.add_argument("--k", type=int, default=3)
    a = p.parse_args()
    print(json.dumps(evaluate(a.embedder, a.k), indent=2))


if __name__ == "__main__":
    main()

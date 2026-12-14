"""Embeddings + Chroma vector store.

Two embedders share one interface:
- OllamaEmbedder: neural embeddings from a local Ollama server (default "nomic-embed-text").
- TfidfEmbedder: offline fallback, so tests and CI run without a model server.
"""

from __future__ import annotations

import os
import uuid
from typing import Protocol

import chromadb
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from vic.rag.knowledge import Chunk, load_chunks

EXACT_SEARCH_MAX = 5000  # above this, use Chroma's approximate HNSW index


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> None: ...
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class TfidfEmbedder:
    """Word and bigram TF-IDF, L2-normalised, as dense vectors (the corpus is small)."""

    name = "tfidf"

    def __init__(self) -> None:
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")

    def fit(self, texts: list[str]) -> None:
        self.vec.fit(texts)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.vec.transform(texts).toarray().astype(np.float32).tolist()


class OllamaEmbedder:
    def __init__(self, model: str = "nomic-embed-text", base_url: str | None = None) -> None:
        from langchain_ollama import OllamaEmbeddings

        self.name = f"ollama:{model}"
        self._emb = OllamaEmbeddings(model=model, base_url=base_url or os.getenv("OLLAMA_HOST"))

    def fit(self, texts: list[str]) -> None:  # pre-trained, nothing to fit
        pass

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._emb.embed_documents(texts)


def make_embedder(spec: str) -> Embedder:
    """'tfidf' or 'ollama:<model>'."""
    if spec == "tfidf":
        return TfidfEmbedder()
    if spec.startswith("ollama:"):
        return OllamaEmbedder(spec.split(":", 1)[1])
    raise ValueError(f"unknown embedder {spec!r}")


class Retriever:
    def __init__(self, embedder: Embedder, chunks: list[Chunk] | None = None) -> None:
        self.embedder = embedder
        self.chunks = chunks if chunks is not None else load_chunks()
        self.by_id = {c.id: c for c in self.chunks}
        texts = [c.text for c in self.chunks]
        embedder.fit(texts)
        client = chromadb.EphemeralClient(settings=chromadb.Settings(anonymized_telemetry=False))
        name = f"kb_{uuid.uuid4().hex[:12]}"  # unique per index; Chroma shares in-process state
        # Wide HNSW search so results are exact and repeatable on a small knowledge base
        # (Chroma's default search width is small, which made rankings vary between runs).
        self.collection = client.create_collection(
            name,
            metadata={"hnsw:space": "cosine", "hnsw:construction_ef": 200, "hnsw:search_ef": 200, "hnsw:M": 32},
        )
        self.collection.add(
            ids=[c.id for c in self.chunks],
            documents=texts,
            embeddings=embedder.embed(texts),
            metadatas=[{"source": c.source, "defect": c.defect or ""} for c in self.chunks],
        )

    def search(self, query: str, k: int = 3, defect: str | None = None) -> list[tuple[Chunk, float]]:
        """Top-k chunks by cosine similarity, optionally only from one defect's catalogue entry."""
        q = np.asarray(self.embedder.embed([query])[0], dtype=np.float32)
        if len(self.chunks) <= EXACT_SEARCH_MAX:
            # Small knowledge base: exact cosine search over the vectors stored in Chroma.
            # Deterministic, and no approximation error (HNSW recall is not 100 %).
            got = self.collection.get(where={"defect": defect} if defect else None, include=["embeddings"])
            m = np.asarray(got["embeddings"], dtype=np.float32)
            sims = m @ q / (np.linalg.norm(m, axis=1) * np.linalg.norm(q) + 1e-12)
            order = sorted(range(len(sims)), key=lambda j: (-round(float(sims[j]), 6), got["ids"][j]))[:k]
            return [(self.by_id[got["ids"][j]], round(float(sims[j]), 4)) for j in order]
        res = self.collection.query(
            query_embeddings=[q.tolist()], n_results=k, where={"defect": defect} if defect else None
        )
        return [(self.by_id[i], round(1 - d, 4)) for i, d in zip(res["ids"][0], res["distances"][0], strict=True)]

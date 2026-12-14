"""Split the markdown knowledge base into retrievable chunks (one chunk per section)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from vic.config import KNOWLEDGE_DIR


@dataclass(frozen=True)
class Chunk:
    id: str  # e.g. "defects/scratches.md#likely-causes"
    source: str  # file path relative to the knowledge folder
    title: str  # document title (first "# " heading)
    section: str  # section heading ("## ")
    text: str
    defect: str | None  # class name for defect catalogue entries, else None


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def chunk_markdown(path: Path, root: Path = KNOWLEDGE_DIR) -> list[Chunk]:
    rel = path.relative_to(root).as_posix()
    lines = path.read_text(encoding="utf-8").splitlines()
    title = next((ln[2:].strip() for ln in lines if ln.startswith("# ")), path.stem)
    defect = path.stem if rel.startswith("defects/") else None
    chunks, section, buf = [], "Overview", []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            # The title and section go into the text so retrieval can match on them too.
            text = f"{title} - {section}\n{body}"
            chunks.append(Chunk(f"{rel}#{_slug(section)}", rel, title, section, text, defect))

    for ln in lines:
        if ln.startswith("## "):
            flush()
            section, buf = ln[3:].strip(), []
        elif not ln.startswith("# "):
            buf.append(ln)
    flush()
    return chunks


def load_chunks(root: Path = KNOWLEDGE_DIR) -> list[Chunk]:
    files = sorted(p for p in root.rglob("*.md") if p.name != "README.md")
    return [c for f in files for c in chunk_markdown(f, root)]

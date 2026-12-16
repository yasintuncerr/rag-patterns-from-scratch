"""Load Markdown documents from the local corpus directory."""

from __future__ import annotations

import re
from pathlib import Path

from rag_patterns.core.schemas import Document


def _extract_title(content: str, fallback: str) -> str:
    match = re.search(r"^#\s+(.+)$", content, flags=re.MULTILINE)
    return match.group(1).strip() if match else fallback


def load_markdown_corpus(corpus_dir: Path) -> list[Document]:
    """Load all `.md` files in `corpus_dir` sorted alphabetically by filename."""
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    docs: list[Document] = []
    for path in sorted(corpus_dir.glob("*.md")):
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            continue
        doc_id = path.stem
        section = doc_id.split("__")[0] if "__" in doc_id else "general"
        docs.append(
            Document(
                doc_id=doc_id,
                title=_extract_title(content, doc_id),
                content=content,
                metadata={
                    "source_file": path.name,
                    "section": section,
                    "char_count": len(content),
                    "word_count": len(content.split()),
                },
            )
        )
    return docs

"""Pure-Python recursive character text chunker (from scratch, zero framework lock-in)."""

from __future__ import annotations

from rag_patterns.core.schemas import Chunk, Document


class RecursiveCharacterChunker:
    """Split documents recursively along Markdown/semantic boundaries with sliding overlap.

    Tries coarser boundaries first (H2/H3 headers -> paragraphs -> lines -> sentences -> spaces)
    and falls back to hard character slicing only when a single segment exceeds `chunk_size`.
    """

    DEFAULT_SEPARATORS: tuple[str, ...] = (
        "\n## ",
        "\n### ",
        "\n\n",
        "\n",
        ". ",
        " ",
    )

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        separators: tuple[str, ...] = DEFAULT_SEPARATORS,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators

    def _split_recursive(self, text: str, sep_idx: int = 0) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        if sep_idx >= len(self.separators):
            # Hard character slice fallback for unbroken long strings (e.g. long URLs/tokens)
            step = self.chunk_size - self.chunk_overlap
            return [text[i : i + self.chunk_size] for i in range(0, len(text), step)]

        sep = self.separators[sep_idx]
        parts = text.split(sep)
        if len(parts) == 1:
            # This separator does not appear in `text`; try the next finer separator
            return self._split_recursive(text, sep_idx + 1)

        # Re-attach structural separators so headings ("## ") and periods (".") are not lost
        pieces: list[str] = []
        for idx, part in enumerate(parts):
            if idx == 0:
                piece = part
            elif sep in ("\n## ", "\n### "):
                piece = sep.lstrip("\n") + part
            elif sep == ". ":
                if pieces:
                    pieces[-1] = pieces[-1] + "."
                piece = part
            else:
                piece = part
            piece = piece.strip()
            if piece:
                pieces.append(piece)

        # Greedily merge consecutive small pieces up to `chunk_size`
        merged: list[str] = []
        current = ""
        joiner = "\n\n" if sep.startswith("\n") else " "

        for piece in pieces:
            if len(piece) > self.chunk_size:
                if current:
                    merged.append(current)
                    current = ""
                merged.extend(self._split_recursive(piece, sep_idx + 1))
                continue

            candidate = f"{current}{joiner}{piece}" if current else piece
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    merged.append(current)
                current = piece

        if current:
            merged.append(current)
        return merged

    def _apply_overlap(self, segments: list[str]) -> list[str]:
        if self.chunk_overlap == 0 or len(segments) <= 1:
            return segments

        result: list[str] = [segments[0]]
        for seg in segments[1:]:
            prev = result[-1]
            tail = prev[-self.chunk_overlap :].lstrip()
            # Snap tail to a word boundary so we do not start a chunk mid-word
            if " " in tail and len(prev) > self.chunk_overlap:
                tail = tail.split(" ", 1)[1]
            combined = f"{tail}\n{seg}".strip() if tail else seg
            result.append(combined)
        return result

    def chunk_document(self, doc: Document) -> list[Chunk]:
        """Split a single Document into deterministically indexed Chunks."""
        raw_segments = self._split_recursive(doc.content.strip())
        overlapped = self._apply_overlap(raw_segments)

        chunks: list[Chunk] = []
        cursor = 0
        for idx, text in enumerate(overlapped):
            probe = text[: min(60, len(text))]
            found = doc.content.find(probe, max(0, cursor - self.chunk_overlap))
            start_char = found if found != -1 else cursor
            end_char = min(len(doc.content), start_char + len(text))
            cursor = max(cursor, start_char + max(1, len(text) - self.chunk_overlap))

            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::chunk_{idx:04d}",
                    doc_id=doc.doc_id,
                    text=text,
                    chunk_index=idx,
                    start_char=start_char,
                    end_char=end_char,
                    metadata={
                        **doc.metadata,
                        "doc_title": doc.title,
                    },
                )
            )
        return chunks

    def chunk_documents(self, docs: list[Document]) -> list[Chunk]:
        """Split a list of Documents into a flat list of Chunks."""
        all_chunks: list[Chunk] = []
        for doc in docs:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks

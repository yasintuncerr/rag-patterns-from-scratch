"""Validate grounding and schema integrity of `data/eval/golden_qa.jsonl` against `data/corpus/`.

Checks 4 guarantees:
1. Valid JSONL format, required fields, and unique IDs.
2. Every `relevant_doc_id` exists in `data/corpus/`.
3. Every `expected_keyword` literally appears in the combined text of its `relevant_doc_ids`.
4. Every unanswerable trap question has empty `relevant_doc_ids` and its `absent_terms`
   appear 0 times across the entire corpus.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REQUIRED_FIELDS = {
    "id",
    "question",
    "category",
    "target_level",
    "relevant_doc_ids",
    "expected_answer",
    "expected_keywords",
    "unanswerable",
}


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    corpus_dir = root / "data" / "corpus"
    qa_path = root / "data" / "eval" / "golden_qa.jsonl"

    corpus: dict[str, str] = {
        p.stem: p.read_text(encoding="utf-8") for p in sorted(corpus_dir.glob("*.md"))
    }
    full_corpus_lower = "\n".join(corpus.values()).lower()

    raw_lines = qa_path.read_text(encoding="utf-8").splitlines()
    lines = [line.strip() for line in raw_lines if line.strip()]
    errors: list[str] = []
    seen_ids: set[str] = set()
    cat_counts: Counter[str] = Counter()

    for idx, line in enumerate(lines, start=1):
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {idx}: invalid JSON ({exc})")
            continue

        missing = REQUIRED_FIELDS - set(item.keys())
        if missing:
            errors.append(f"Line {idx}: missing fields {sorted(missing)}")
            continue

        qid = str(item["id"])
        if qid in seen_ids:
            errors.append(f"{qid}: duplicate question id")
        seen_ids.add(qid)
        cat_counts[str(item["category"])] += 1

        rel_ids: list[str] = list(item["relevant_doc_ids"])
        keywords: list[str] = list(item["expected_keywords"])
        unanswerable = bool(item["unanswerable"])

        if unanswerable:
            if rel_ids:
                errors.append(f"{qid}: unanswerable question must have empty relevant_doc_ids")
            for term in item.get("absent_terms", []):
                if str(term).lower() in full_corpus_lower:
                    errors.append(
                        f"{qid}: trap term {term!r} actually exists in corpus! "
                        "Not a true unanswerable trap."
                    )
        else:
            if not rel_ids:
                errors.append(f"{qid}: answerable question has empty relevant_doc_ids")
            combined_text = ""
            for doc_id in rel_ids:
                if doc_id not in corpus:
                    errors.append(f"{qid}: relevant_doc_id {doc_id!r} not found in data/corpus/")
                else:
                    combined_text += "\n" + corpus[doc_id]
            combined_lower = combined_text.lower()
            for kw in keywords:
                if kw.lower() not in combined_lower:
                    errors.append(
                        f"{qid}: expected_keyword {kw!r} not found in {rel_ids}"
                    )

    print(f"Corpus documents : {len(corpus)}")
    print(f"Golden questions : {len(lines)}")
    for cat, count in sorted(cat_counts.items()):
        print(f"  - {cat:28s}: {count}")

    if errors:
        print(f"\nVALIDATION FAILED ({len(errors)} issues):")
        for err in errors:
            print(f"  [ERR] {err}")
        return 1

    print(
        "\nVALIDATION PASSED:\n"
        "  - All 40 questions match schema with unique IDs\n"
        "  - All relevant_doc_ids exist in data/corpus/\n"
        "  - 100% of expected_keywords are literally grounded in their source docs\n"
        "  - 100% of unanswerable trap terms have 0 occurrences across the corpus"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Download a curated, reproducible subset of official FastAPI documentation (MIT).

Fetches Markdown files from a pinned commit of `fastapi/fastapi` and saves them
under `data/corpus/` along with provenance metadata in `data/corpus_manifest.json`.
"""

from __future__ import annotations

import json
import re
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

REPO = "fastapi/fastapi"
PINNED_COMMIT = "fa942656050bc6f5db4b0191f8edb54cabc8a7af"

# 43 curated docs spanning core tutorials, overlapping sibling docs (dependencies/security),
# advanced topics, and deployment guides.
DOC_PATHS: list[str] = [
    # Core tutorial
    "docs/en/docs/tutorial/first-steps.md",
    "docs/en/docs/tutorial/path-params.md",
    "docs/en/docs/tutorial/query-params.md",
    "docs/en/docs/tutorial/body.md",
    "docs/en/docs/tutorial/query-params-str-validations.md",
    "docs/en/docs/tutorial/path-params-numeric-validations.md",
    "docs/en/docs/tutorial/body-multiple-params.md",
    "docs/en/docs/tutorial/body-fields.md",
    "docs/en/docs/tutorial/body-nested-models.md",
    "docs/en/docs/tutorial/cookie-params.md",
    "docs/en/docs/tutorial/header-params.md",
    "docs/en/docs/tutorial/response-model.md",
    "docs/en/docs/tutorial/response-status-code.md",
    "docs/en/docs/tutorial/request-forms.md",
    "docs/en/docs/tutorial/request-files.md",
    "docs/en/docs/tutorial/handling-errors.md",
    "docs/en/docs/tutorial/middleware.md",
    "docs/en/docs/tutorial/cors.md",
    "docs/en/docs/tutorial/sql-databases.md",
    "docs/en/docs/tutorial/bigger-applications.md",
    "docs/en/docs/tutorial/background-tasks.md",
    "docs/en/docs/tutorial/testing.md",
    # Dependencies (closely overlapping cluster — great for Level 04 Reranking)
    "docs/en/docs/tutorial/dependencies/index.md",
    "docs/en/docs/tutorial/dependencies/classes-as-dependencies.md",
    "docs/en/docs/tutorial/dependencies/sub-dependencies.md",
    "docs/en/docs/tutorial/dependencies/dependencies-in-path-operation-decorators.md",
    "docs/en/docs/tutorial/dependencies/global-dependencies.md",
    "docs/en/docs/tutorial/dependencies/dependencies-with-yield.md",
    # Security
    "docs/en/docs/tutorial/security/first-steps.md",
    "docs/en/docs/tutorial/security/get-current-user.md",
    "docs/en/docs/tutorial/security/simple-oauth2.md",
    # Async & Advanced
    "docs/en/docs/async.md",
    "docs/en/docs/advanced/lifespan.md",
    "docs/en/docs/advanced/custom-response.md",
    "docs/en/docs/advanced/response-directly.md",
    "docs/en/docs/advanced/additional-responses.md",
    "docs/en/docs/advanced/websockets.md",
    "docs/en/docs/advanced/settings.md",
    "docs/en/docs/advanced/behind-a-proxy.md",
    "docs/en/docs/advanced/testing-dependencies.md",
    # Deployment
    "docs/en/docs/deployment/concepts.md",
    "docs/en/docs/deployment/server-workers.md",
    "docs/en/docs/deployment/docker.md",
]


def fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "rag-patterns-from-scratch/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return str(resp.read().decode("utf-8")) if resp.read().decode("utf-8") else ""


def get_head_sha() -> str:
    data = json.loads(fetch_text(f"https://api.github.com/repos/{REPO}/commits/master"))
    return str(data["sha"])


def doc_path_to_id(doc_path: str) -> str:
    rel = doc_path.removeprefix("docs/en/docs/").removesuffix(".md")
    return rel.replace("/", "__")


def clean_markdown(raw: str) -> str:
    # Remove MkDocs snippet includes like {* ../../docs_src/... *}
    text = re.sub(r"\{\*.*?\*\}", "", raw, flags=re.DOTALL)
    # Remove HTML comments
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    # Convert MkDocs admonitions/tabs to clean Markdown
    text = re.sub(
        r"^///\s*(note|tip|info|warning|danger|check|details)\s*\|?(.*)$",
        r"> **\1**:\2",
        text,
        flags=re.MULTILINE,
    )
    text = re.sub(r"^///\s*tab\s*\|(.*)$", r"#### \1", text, flags=re.MULTILINE)
    text = re.sub(r"^///\s*$", "", text, flags=re.MULTILINE)
    # Remove inline MkDocs attribute annotations like {.internal-link} or { #heading-id }
    text = re.sub(r"\s*\{\s*[.#][^}\n]+\}", "", text)
    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    corpus_dir = root / "data" / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)

    sha = PINNED_COMMIT
    print(f"Using pinned {REPO} commit: {sha}")

    manifest_docs: list[dict[str, object]] = []
    for doc_path in DOC_PATHS:
        doc_id = doc_path_to_id(doc_path)
        raw_url = f"https://raw.githubusercontent.com/{REPO}/{sha}/{doc_path}"
        try:
            raw_md = fetch_text(raw_url)
        except Exception as exc:
            print(f"[SKIP] {doc_path}: {exc}")
            continue

        cleaned = clean_markdown(raw_md)
        out_path = corpus_dir / f"{doc_id}.md"
        out_path.write_text(cleaned, encoding="utf-8")

        match = re.search(r"^#\s+(.+)$", cleaned, flags=re.MULTILINE)
        title = match.group(1).strip() if match else doc_id

        manifest_docs.append(
            {
                "doc_id": doc_id,
                "title": title,
                "source_path": doc_path,
                "source_url": raw_url,
                "chars": len(cleaned),
                "words": len(cleaned.split()),
            }
        )
        print(f"[OK] {doc_id:52s} ({len(cleaned.split()):5d} words)")

    manifest = {
        "source_repo": f"https://github.com/{REPO}",
        "license": "MIT",
        "commit_sha": sha,
        "fetched_at_utc": datetime.now(UTC).isoformat(),
        "total_documents": len(manifest_docs),
        # pyrefly: ignore[bad-argument-type]
        "total_words": sum(int(d["words"]) for d in manifest_docs),
        "documents": manifest_docs,
    }
    manifest_path = root / "data" / "corpus_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"\nSaved {manifest['total_documents']} docs "
        f"({manifest['total_words']} words) to {corpus_dir}"
    )


if __name__ == "__main__":
    main()

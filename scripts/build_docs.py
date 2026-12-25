"""Build the documentation site in `docs/`.

- Renders `docs/notes/*.md` to HTML, with math as MathML so no browser library is needed.
- Writes the shared <head> and header into the hand-written pages, between marker comments.

GitHub renders the Mermaid diagrams in the notes itself. The site shows the matching
HTML diagram from `docs/notes/figures/` instead, so update both when a diagram changes.

Usage:
    python scripts/build_docs.py          # write the pages
    python scripts/build_docs.py --check  # fail if any page is out of date
"""

from __future__ import annotations

import argparse
import html
import re
from dataclasses import dataclass
from pathlib import Path

from latex2mathml.converter import convert as latex_to_mathml
from markdown_it import MarkdownIt
from markdown_it.token import Token
from mdit_py_plugins.dollarmath import dollarmath_plugin

DOCS = Path(__file__).resolve().parent.parent / "docs"
REPO_URL = "https://github.com/yasintuncerr/rag-patterns-from-scratch"
SITE_URL = "https://yasintuncerr.github.io/rag-patterns-from-scratch/"


@dataclass(frozen=True)
class Topic:
    nav: str
    note: str  # file name in docs/notes, without extension
    visualizer: str  # file name in docs/visualizers, without extension


TOPICS = (
    Topic("Naive RAG", "01-naive-rag-cosine", "numpy-cosine"),
    Topic("Hybrid search", "02-hybrid-bm25-rrf", "bm25-curve"),
    Topic("HNSW", "bonus-hnsw-ann", "hnsw"),
)

THEME_SCRIPT = (
    "<script>try{const t=localStorage.getItem('rag-color-scheme');"
    "if(t==='light'||t==='dark')document.documentElement.dataset.theme=t}catch{}</script>"
)


def head(root: str) -> str:
    return f"""\
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="color-scheme" content="light dark" />
  {THEME_SCRIPT}
  <link rel="stylesheet" href="{root}assets/theme.css" />
  <script src="{root}assets/theme-toggle.js"></script>"""


def header(root: str, topic: Topic | None) -> str:
    def link(href: str, label: str, active: bool) -> str:
        current = ' aria-current="true"' if active else ""
        return f'        <a href="{root}{href}"{current}>{label}</a>'

    links = "\n".join(
        [link("index.html", "Overview", topic is None)]
        + [link(f"notes/{t.note}.html", t.nav, t is topic) for t in TOPICS]
        + [f'        <a href="{REPO_URL}">GitHub</a>']
    )
    return f"""\
  <a class="skip-link" href="#main">Skip to content</a>
  <header class="site-header">
    <div class="site-header-inner">
      <a class="site-name" href="{root}index.html">RAG Patterns From Scratch</a>
      <nav class="site-nav" aria-label="Site">
{links}
      </nav>
      <button id="theme-toggle" type="button" class="btn" hidden>Dark theme</button>
    </div>
  </header>"""


def view_switch(topic: Topic, view: str) -> str:
    def link(href: str, label: str, active: bool) -> str:
        current = ' aria-current="page"' if active else ""
        return f'      <a href="{href}"{current}>{label}</a>'

    theory = link(f"../notes/{topic.note}.html", "Theory", view == "theory")
    interactive = link(
        f"../visualizers/{topic.visualizer}.html", "Interactive", view == "interactive"
    )
    return f"""\
    <nav class="view-switch" aria-label="{topic.nav} pages">
{theory}
{interactive}
    </nav>"""


def slugify(text: str) -> str:
    return re.sub(r"[\s_]+", "-", re.sub(r"[^\w\s-]", "", text.lower())).strip("-")


def resolve_link(href: str) -> str:
    """Point links that work on GitHub at the matching page of the site."""
    if href.startswith(SITE_URL):
        return "../" + href.removeprefix(SITE_URL)
    if href.startswith("../../"):
        return f"{REPO_URL}/blob/main/{href.removeprefix('../../')}"
    if not href.startswith("http"):
        return re.sub(r"\.md(?=#|$)", ".html", href)
    return href


def plain_text(inline: Token) -> str:
    return "".join(t.content for t in inline.children or [])


def render_math(content: str, options: dict[str, bool]) -> str:
    display = options["display_mode"]
    return latex_to_mathml(content.strip(), display="block" if display else "inline")


def render_note(topic: Topic) -> str:
    source = (DOCS / "notes" / f"{topic.note}.md").read_text(encoding="utf-8")
    md = MarkdownIt("commonmark").enable("table")
    dollarmath_plugin(md, renderer=render_math, allow_labels=False)
    tokens = md.parse(source)

    title = ""
    summary = ""
    toc: list[tuple[str, str]] = []
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            text = plain_text(tokens[i + 1])
            if token.tag == "h1":
                title = text
                continue
            slug = slugify(text)
            token.attrSet("id", slug)
            if token.tag == "h2":
                toc.append((slug, text))
            anchor = Token("html_inline", "", 0)
            anchor.content = (
                f'<a class="anchor" href="#{slug}" '
                f'aria-label="Link to section: {html.escape(text)}">#</a>'
            )
            (tokens[i + 1].children or []).append(anchor)
        elif token.type == "paragraph_open" and not summary:
            summary = plain_text(tokens[i + 1])
        elif token.type in ("th_open", "td_open") and "right" in str(token.attrGet("style")):
            token.attrs = {"class": "num"}
        elif token.type == "inline":
            for child in token.children or []:
                if child.type == "link_open":
                    child.attrSet("href", resolve_link(str(child.attrGet("href"))))

    body = md.renderer.render(tokens, md.options, {})
    figure = (DOCS / "notes" / "figures" / f"{topic.note}.html").read_text(encoding="utf-8")
    body, replaced = re.subn(
        r'<pre><code class="language-mermaid">.*?</code></pre>',
        lambda _: figure.strip(),
        body,
        flags=re.DOTALL,
    )
    if replaced != 1:
        raise ValueError(f"{topic.note}.md: expected 1 Mermaid diagram, found {replaced}")
    # Wide tables, code, and formulas scroll on their own, and can be scrolled from the keyboard.
    body = body.replace("<table>", '<div class="table-wrap" tabindex="0"><table>')
    body = body.replace("</table>", "</table></div>")
    body = body.replace("<pre>", '<pre tabindex="0">')
    body = body.replace('<div class="math block">', '<div class="math-block" tabindex="0">')

    toc_items = "\n".join(
        f'          <li><a href="#{slug}">{html.escape(text)}</a></li>' for slug, text in toc
    )
    index = TOPICS.index(topic)
    page_links = []
    if index > 0:
        previous = TOPICS[index - 1]
        page_links.append(f'<a href="{previous.note}.html">← {previous.nav}</a>')
    if index + 1 < len(TOPICS):
        following = TOPICS[index + 1]
        page_links.append(f'<a href="{following.note}.html">{following.nav} →</a>')

    return f"""\
<!DOCTYPE html>
<!-- Generated from {topic.note}.md by scripts/build_docs.py. Edit the Markdown file instead. -->
<html lang="en">
<head>
{head("../")}
  <title>{html.escape(title)} | RAG Patterns From Scratch</title>
  <meta name="description" content="{html.escape(summary)}" />
</head>
<body>
{header("../", topic)}
  <div class="note-layout">
    <main id="main" class="note" tabindex="-1">
{view_switch(topic, "theory")}
{body.strip()}
      <nav class="page-nav" aria-label="Previous and next topic">
        {" ".join(page_links)}
      </nav>
    </main>
    <aside class="toc">
      <nav class="toc-inner" aria-label="On this page">
        <p>On this page</p>
        <ol>
{toc_items}
        </ol>
      </nav>
    </aside>
  </div>
</body>
</html>
"""


def fill_markers(path: Path, blocks: dict[str, str]) -> str:
    """Replace the text between `<!-- build:NAME -->` and `<!-- /build:NAME -->`."""
    page = path.read_text(encoding="utf-8")
    for name, content in blocks.items():
        start, end = f"<!-- build:{name} -->", f"<!-- /build:{name} -->"
        if page.count(start) != 1 or page.count(end) != 1:
            raise ValueError(f"{path.name}: expected exactly one '{name}' marker pair")
        before, rest = page.split(start)
        after = rest.split(end)[1]
        page = f"{before}{start}\n{content}\n  {end}{after}"
    return page


def build_pages() -> dict[Path, str]:
    index = DOCS / "index.html"
    pages = {index: fill_markers(index, {"head": head(""), "header": header("", None)})}
    for topic in TOPICS:
        pages[DOCS / "notes" / f"{topic.note}.html"] = render_note(topic)
        visualizer = DOCS / "visualizers" / f"{topic.visualizer}.html"
        blocks = {
            "head": head("../"),
            "header": header("../", topic),
            "switch": view_switch(topic, "interactive"),
        }
        pages[visualizer] = fill_markers(visualizer, blocks)
    return pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the documentation site.")
    parser.add_argument("--check", action="store_true", help="Fail if any page is out of date")
    args = parser.parse_args()

    stale = [
        (path, page)
        for path, page in build_pages().items()
        if not path.exists() or path.read_text(encoding="utf-8") != page
    ]
    names = ", ".join(str(path.relative_to(DOCS)) for path, _ in stale)
    if args.check:
        if stale:
            raise SystemExit(f"Out of date: {names}. Run: python scripts/build_docs.py")
        print("Documentation is up to date.")
        return
    for path, page in stale:
        path.write_text(page, encoding="utf-8")
    print(f"Updated: {names}" if stale else "Nothing to update.")


if __name__ == "__main__":
    main()

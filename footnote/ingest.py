"""Read a folder of documents into passages that remember where they came from.

A passage is a paragraph (text between blank lines). Each one keeps its source
file and the line range it spans, so an answer built from it can point back to
the exact lines. Plain text and Markdown are read directly; PDFs are read only
if the optional `pypdf` package is installed, and are skipped otherwise.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst"}
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")


@dataclass(frozen=True)
class Passage:
    text: str
    source: str       # path relative to the folder that was loaded
    line_start: int   # 1-based, inclusive
    line_end: int     # 1-based, inclusive

    @property
    def where(self) -> str:
        if self.line_start == self.line_end:
            return f"{self.source}:{self.line_start}"
        return f"{self.source}:{self.line_start}-{self.line_end}"

    def sentences(self) -> list[str]:
        parts = _SENTENCE.split(self.text.strip())
        return [s.strip() for s in parts if s.strip()]


def _strip_markdown(line: str) -> str:
    line = re.sub(r"^\s{0,3}#{1,6}\s+", "", line)   # headings
    line = re.sub(r"^\s{0,3}[-*+]\s+", "", line)     # bullets
    line = re.sub(r"`([^`]*)`", r"\1", line)          # inline code
    return line


def passages_from_text(text: str, source: str, min_chars: int = 25) -> list[Passage]:
    """Split one document's text into paragraph passages with line ranges."""
    lines = text.splitlines()
    passages: list[Passage] = []
    buf: list[str] = []
    start = 0
    for i, raw in enumerate(lines, start=1):
        line = _strip_markdown(raw).strip()
        if line:
            if not buf:
                start = i
            buf.append(line)
        elif buf:
            joined = " ".join(buf)
            if len(joined) >= min_chars:
                passages.append(Passage(joined, source, start, i - 1))
            buf = []
    if buf:
        joined = " ".join(buf)
        if len(joined) >= min_chars:
            passages.append(Passage(joined, source, start, len(lines)))
    return passages


def _read_pdf(path: Path) -> list[str]:
    try:
        import pypdf
    except ImportError:
        return []
    reader = pypdf.PdfReader(str(path))
    return [page.extract_text() or "" for page in reader.pages]


def load_folder(folder: str | Path) -> list[Passage]:
    """Load every readable document under a folder into passages."""
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"no such folder: {root}")
    passages: list[Passage] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(root))
        if path.suffix.lower() in TEXT_SUFFIXES:
            passages.extend(passages_from_text(path.read_text(encoding="utf-8", errors="replace"), rel))
        elif path.suffix.lower() == ".pdf":
            for n, page_text in enumerate(_read_pdf(path), start=1):
                for p in passages_from_text(page_text, f"{rel} (page {n})"):
                    passages.append(p)
    return passages

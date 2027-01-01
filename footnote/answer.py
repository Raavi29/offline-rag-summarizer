"""Turn retrieved passages into a short answer where every sentence is cited.

This is deliberately extractive: the answer is built only from sentences that
appear in the documents, each tagged with a footnote marker that maps to the
file and line range it came from. Nothing is paraphrased or invented, so the
citations are exact and the tool never makes up an answer it cannot support.
"""
from __future__ import annotations

from dataclasses import dataclass

from .index import Index
from .ingest import Passage

NO_ANSWER = "I couldn't find anything about that in these documents."


@dataclass(frozen=True)
class Citation:
    marker: int      # the [n] shown in the text
    where: str       # e.g. "notes.md:12-15"
    source: str


@dataclass(frozen=True)
class Answer:
    text: str                 # the cited answer, or NO_ANSWER
    citations: list[Citation]
    found: bool

    def render(self) -> str:
        if not self.found:
            return NO_ANSWER
        lines = [self.text, "", "Sources"]
        for c in self.citations:
            lines.append(f"  [{c.marker}] {c.where}")
        return "\n".join(lines)


def answer_question(index: Index, question: str, max_sentences: int = 3,
                    min_sentence_score: float = 0.06) -> Answer:
    hits = index.search(question)
    if not hits:
        return Answer(NO_ANSWER, [], found=False)

    # Gather candidate sentences from the retrieved passages, keeping each
    # sentence tied to the passage (and therefore the source) it came from.
    candidates: list[tuple[str, Passage]] = []
    for passage, _ in hits:
        for sentence in passage.sentences():
            candidates.append((sentence, passage))

    sentences = [s for s, _ in candidates]
    ranked = index.score_sentences(question, sentences)
    owner = {s: p for s, p in candidates}

    chosen: list[tuple[str, Passage]] = []
    seen: set[str] = set()
    for sentence, score in ranked:
        if score < min_sentence_score:
            break
        if sentence in seen:
            continue
        seen.add(sentence)
        chosen.append((sentence, owner[sentence]))
        if len(chosen) >= max_sentences:
            break

    if not chosen:
        return Answer(NO_ANSWER, [], found=False)

    # Assign footnote markers, one per distinct source location.
    markers: dict[str, Citation] = {}
    parts: list[str] = []
    for sentence, passage in chosen:
        where = passage.where
        if where not in markers:
            markers[where] = Citation(len(markers) + 1, where, passage.source)
        parts.append(f"{sentence} [{markers[where].marker}]")

    citations = sorted(markers.values(), key=lambda c: c.marker)
    return Answer(" ".join(parts), citations, found=True)

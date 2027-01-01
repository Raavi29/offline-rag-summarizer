"""A TF-IDF index over passages, for retrieving the ones a question is about."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .ingest import Passage


class Index:
    """Build once over a list of passages, then `search` it with a question."""

    def __init__(self, passages: list[Passage]):
        if not passages:
            raise ValueError("no passages to index — is the folder empty?")
        self.passages = passages
        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._matrix = self._vectorizer.fit_transform(p.text for p in passages)

    def search(self, query: str, k: int = 4, min_score: float = 0.05) -> list[tuple[Passage, float]]:
        """Top-k passages whose cosine similarity to the query clears min_score."""
        q = self._vectorizer.transform([query])
        scores = cosine_similarity(q, self._matrix).ravel()
        order = scores.argsort()[::-1][:k]
        return [(self.passages[i], float(scores[i])) for i in order if scores[i] >= min_score]

    def score_sentences(self, query: str, sentences: list[str]) -> list[tuple[str, float]]:
        """Rank individual sentences against the query, using the same vocabulary."""
        if not sentences:
            return []
        q = self._vectorizer.transform([query])
        s = self._vectorizer.transform(sentences)
        scores = cosine_similarity(q, s).ravel()
        pairs = zip(sentences, (float(x) for x in scores), strict=True)
        return sorted(pairs, key=lambda t: t[1], reverse=True)

"""Footnote — answer questions from your own documents, and cite every source."""
from .answer import Answer, Citation, answer_question
from .index import Index
from .ingest import Passage, load_folder

__all__ = ["Passage", "load_folder", "Index", "Answer", "Citation", "answer_question"]

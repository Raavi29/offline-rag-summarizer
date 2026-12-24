"""Tests for the offline LLM-course pieces. Run: python llm/tests/test_llm.py
(or: python -m pytest llm/tests -q)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from summarizer import clean_html, split_sentences, extractive_summary  # noqa: E402
from rag_demo import MiniRAG, KNOWLEDGE  # noqa: E402
from tokenize_demo import count_tokens, ENGLISH, HINDI  # noqa: E402

SAMPLE_HTML = """
<html><head><title>x</title><style>.a{}</style></head>
<body><nav>menu home about</nav>
<p>Organic farming avoids synthetic pesticides and fertilisers.</p>
<p>It focuses on soil health, crop rotation and composting.</p>
<p>Consumers choose organic produce for taste and sustainability.</p>
<script>evil()</script><footer>copyright</footer></body></html>
"""


def test_clean_html_strips_script_style_nav_footer():
    text = clean_html(SAMPLE_HTML)
    assert "Organic farming" in text
    assert "evil()" not in text and "menu home" not in text and "copyright" not in text


def test_split_sentences():
    s = split_sentences("This is one sentence here. And here is a second one too.")
    assert len(s) == 2


def test_extractive_summary_has_sections():
    out = extractive_summary(clean_html(SAMPLE_HTML), n=2)
    assert "### Overview" in out and "### Key points" in out
    assert "- " in out  # bullet list


def test_rag_retrieves_relevant_doc():
    rag = MiniRAG(KNOWLEDGE)
    hits = rag.retrieve("Tell me about the RAG technique for documents", k=1)
    assert hits and "RAG" in hits[0][0]


def test_rag_answer_is_grounded():
    rag = MiniRAG(KNOWLEDGE)
    ans = rag.answer("How do I adapt a model to my own task?")
    assert "fine-tun" in ans.lower() or "labelled" in ans.lower()


def test_hindi_costs_more_tokens_than_english():
    assert count_tokens(HINDI) > count_tokens(ENGLISH)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("All LLM checks passed.")

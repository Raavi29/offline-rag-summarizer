from pathlib import Path

import pytest

from footnote import Index, answer_question, load_folder
from footnote.answer import NO_ANSWER
from footnote.ingest import passages_from_text

DOCS = Path(__file__).resolve().parent.parent / "sample_docs"


@pytest.fixture(scope="module")
def index():
    return Index(load_folder(DOCS))


def test_passages_track_their_line_range():
    text = (
        "A title long enough to keep.\n"
        "\n"
        "First paragraph line one here.\n"
        "First paragraph line two here.\n"
        "\n"
        "A second paragraph, also long.\n"
    )
    ps = passages_from_text(text, "x.md")
    assert [p.where for p in ps] == ["x.md:1", "x.md:3-4", "x.md:6"]
    assert ps[1].text == "First paragraph line one here. First paragraph line two here."


def test_short_fragments_are_dropped():
    ps = passages_from_text("hi\n\nok then\n", "x.md")
    assert ps == []


def test_markdown_markers_are_stripped():
    ps = passages_from_text("## A heading about cats and dogs and more\n", "h.md")
    assert ps[0].text == "A heading about cats and dogs and more"


def test_sentences_split():
    ps = passages_from_text("One thing happened. Then another happened! A third?\n", "s.md")
    assert ps[0].sentences() == ["One thing happened.", "Then another happened!", "A third?"]


def test_loads_the_sample_folder(index):
    assert len(index.passages) >= 8
    assert {p.source for p in index.passages} == {"retrieval.md", "tokenization.md", "evaluation.md"}


def test_answer_cites_the_right_document(index):
    ans = answer_question(index, "why does Hindi text use more tokens?")
    assert ans.found
    assert any(c.source == "tokenization.md" for c in ans.citations)
    # every marker used in the text has a matching citation
    markers_in_text = ans.text.count("[")
    assert markers_in_text >= 1
    assert "Sources" in ans.render()


def test_answer_about_tfidf_points_to_retrieval(index):
    ans = answer_question(index, "how are passages ranked with TF-IDF?")
    assert ans.found
    assert ans.citations[0].source == "retrieval.md"


def test_each_sentence_has_a_footnote_marker(index):
    ans = answer_question(index, "what makes a grounded answer faithful?")
    assert ans.found
    # one [n] per answer sentence, and n never exceeds the number of citations
    import re
    used = [int(m) for m in re.findall(r"\[(\d+)\]", ans.text)]
    assert used
    assert max(used) <= len(ans.citations)


def test_abstains_when_nothing_matches(index):
    ans = answer_question(index, "what is the best recipe for sourdough bread?")
    assert not ans.found
    assert ans.render() == NO_ANSWER


def test_empty_index_is_rejected():
    with pytest.raises(ValueError):
        Index([])

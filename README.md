# Footnote

Ask a question of your own documents and get a short answer where **every sentence
is footnoted to the file and line it came from**. It runs fully offline — no API
key, no GPU, no data leaves your machine — and when the documents don't cover a
question, it says so instead of guessing.

```
$ python -m footnote ask "why does Hindi text use more tokens?" --docs sample_docs

The same sentence can therefore use several times as many tokens in Hindi as in
English, which raises both the cost and the latency of a request. [1] Text in Indian
languages such as Hindi usually costs more tokens for the same meaning, because those
scripts are represented as many small pieces rather than whole words. [1]

Sources
  [1] tokenization.md:7-12
  [2] tokenization.md:3-5
```

## Why "footnote"

Most document-answering tools either paraphrase (and can quietly invent things) or
hand you a pile of "relevant" passages and leave you to find the answer. Footnote
does neither. The answer is **extractive**: it is built only from sentences that
appear in your documents, each tagged with a marker that maps to an exact source
location. You can open the file, jump to the line, and confirm every claim in
seconds — and so can anyone reviewing the answer.

Two properties make this trustworthy:

- **It cites, precisely.** Every sentence carries a `[n]` that resolves to
  `file:line-start–line-end`, not just a filename.
- **It abstains.** If nothing in the documents clears a relevance threshold, the
  answer is *"I couldn't find anything about that in these documents"* — never a
  plausible-sounding guess.

## How it works

1. **Ingest** (`footnote/ingest.py`) — walk a folder, read `.txt`/`.md`/`.rst`
   (and `.pdf` if `pypdf` is installed), and split each file into paragraph
   *passages*, remembering the source path and line range of each.
2. **Index** (`footnote/index.py`) — a TF-IDF index (unigrams + bigrams) over the
   passages. Retrieval is ordinary cosine similarity, which is fast and needs no
   model.
3. **Answer** (`footnote/answer.py`) — retrieve the top passages, re-rank their
   individual sentences against the question, keep the best few above a threshold,
   and attach a footnote to each. One marker per distinct source location.

The whole thing is a few hundred lines with two dependencies: scikit-learn and
numpy.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m footnote ask "how are passages ranked?" --docs sample_docs
.venv/bin/python -m footnote repl --docs ./my-notes      # ask one after another

.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest        # 10 tests
```

Point `--docs` at any folder of your own notes, papers or docs. Add `pypdf`
(uncomment it in `requirements.txt`) to let it read PDFs too.

## Honest limits

- It is extractive, so it quotes your documents rather than rephrasing them — good
  for faithfulness, less fluent than a model would be.
- TF-IDF matches on words, not meaning: a question about "cars" won't find a passage
  that only says "automobiles". Swapping the retriever for sentence-embeddings and a
  vector store is the natural next step, and the interface here wouldn't change.
- Sentence splitting is rule-based, so unusual punctuation can group sentences
  together; the citation still points at the right lines.

Built from two earlier practice projects — an offline retrieval demo and a
hand-written NLP toolkit — reworked into one tool that does a single job well.

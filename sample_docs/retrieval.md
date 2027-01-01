# Retrieval-augmented answering

A retrieval-augmented system answers a question in two steps. First it retrieves
the few passages from a collection that are most relevant to the question. Then
it builds an answer using only those passages, rather than from memory. The
benefit is that every claim can be traced back to a source, and the system can
say it does not know when nothing relevant is found.

## How passages are ranked

TF-IDF is a simple, fast way to rank text without a model or a GPU. It scores a
word highly when it appears often in one passage but rarely across the whole
collection, so common words count for little and distinctive words count for a
lot. The question and each passage become vectors of these scores, and the
passages closest to the question vector are retrieved first.

## Where embeddings help

An embedding is a vector that places text with a similar meaning near other text
with a similar meaning, even when the words differ. A production system swaps
TF-IDF for embeddings and a vector database so that a question about "cars" can
still match a passage about "automobiles". TF-IDF cannot do that, because it
matches on the words themselves.

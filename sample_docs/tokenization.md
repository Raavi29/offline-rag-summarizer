# Tokens and why they differ by language

A language model does not read characters or words directly. It reads tokens,
which are pieces of text the model was trained to recognise. A token is often a
whole common word, or a word fragment, or a single character for rarer text.

English text is cheap in tokens because the model's vocabulary was built mostly
from English, so common English words are each a single token. Text in Indian
languages such as Hindi usually costs more tokens for the same meaning, because
those scripts are represented as many small pieces rather than whole words. The
same sentence can therefore use several times as many tokens in Hindi as in
English, which raises both the cost and the latency of a request.

Because a model has a fixed token limit per request, token count also decides how
much of a document can be sent at once. This is one reason retrieval matters: it
sends only the few passages that are needed, instead of the whole document.

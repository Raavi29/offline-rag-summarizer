"""
Mini RAG (Retrieval-Augmented Generation) demo — LLM course, Assignment 5.

RAG = fetch the few documents most relevant to a question, then answer using
only those. A real system uses vector embeddings + an LLM; this runnable demo
uses TF-IDF retrieval + an extractive answer, so you can see the *shape* of RAG
with no API key:

    question -> retrieve top-k chunks -> build a grounded answer

Swap the retriever for sentence-transformers embeddings and the answer step for
an LLM call, and you have the production version (see docs/GUIDE.md).

Run:  python rag_demo.py
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# A tiny knowledge base (each entry is a "document chunk").
KNOWLEDGE = [
    "Tutedude's all-access pack includes courses in Python, SQL, DBMS, DSA and Java.",
    "The RAG technique retrieves relevant documents and feeds them to a language model.",
    "Vector databases store embeddings and support fast nearest-neighbour search.",
    "A prompt's temperature controls randomness: low is focused, high is creative.",
    "Tokenization splits text into tokens; Indian-language text often uses more tokens.",
    "Fine-tuning adapts a pretrained model to a specific task using labelled examples.",
    "An embedding is a vector that places similar pieces of text near each other.",
]


class MiniRAG:
    def __init__(self, documents):
        self.documents = documents
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(documents)

    def retrieve(self, query, k=2):
        q = self.vectorizer.transform([query])
        sims = cosine_similarity(q, self.matrix).ravel()
        top = sims.argsort()[::-1][:k]
        return [(self.documents[i], float(sims[i])) for i in top if sims[i] > 0]

    def answer(self, query, k=2):
        hits = self.retrieve(query, k)
        if not hits:
            return "I don't have information on that in the knowledge base."
        context = " ".join(doc for doc, _ in hits)
        # Extractive "generation": the answer is grounded in retrieved context.
        return f"Based on what I found: {context}"


def main():
    rag = MiniRAG(KNOWLEDGE)
    for q in ["What is RAG?",
              "Why does Hindi text cost more tokens?",
              "How do I adapt a model to my own task?"]:
        print(f"Q: {q}")
        print(f"A: {rag.answer(q)}\n")


if __name__ == "__main__":
    main()

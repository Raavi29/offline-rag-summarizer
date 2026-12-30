# Offline RAG and summarizer

Three small programs that show how language model apps work, without an API key or a GPU.

| File | What it does |
|---|---|
| `rag_demo.py` | Answers questions from a small set of documents: find the closest ones with TF-IDF, then answer only from those |
| `summarizer.py` | Fetches a web page or file, cleans it and summarizes it. Works offline by picking the key sentences, or with Groq, Gemini or Ollama if you add a key |
| `tokenize_demo.py` | Compares how many tokens the same sentence takes in English and Hindi |

## Run it

```
pip install -r requirements.txt
python rag_demo.py
python tokenize_demo.py
python summarizer.py --file some.txt --model extractive
pytest tests        # 6 tests
```

## Limits

The offline mode finds and copies sentences, it does not write new ones. The Groq, Gemini and Ollama paths are in the code but have not been tested with real keys. The [study notes](docs/GUIDE.md) cover what a production version would swap in, such as embeddings and a vector database.

## About this repo

This is a worked project based on a Tutedude course, and I am still studying it. It is coursework, not original research, and nothing here was submitted to the course.

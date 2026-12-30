# Large Language Models — study guide

The longer study notes for this project. Commands run from the top folder of the repo.


This course is hands-on with real LLMs, which need free API keys (Groq, Gemini),
a local model runner (Ollama), and sometimes a GPU (Hugging Face fine-tuning).
Those can't run inside this study repo, so here you get:

1. **Runnable, offline pieces** that teach the core mechanics with no key:
   - `summarizer.py` — the full fetch → clean → summarize pipeline, with the
     real Groq/Gemini/Ollama calls coded in *and* an offline extractive backend.
   - `rag_demo.py` — a working mini-RAG (retrieve then answer) over a small
     knowledge base, using TF-IDF retrieval.
   - `tokenize_demo.py` — shows why Hindi costs ~5× the tokens of English.
   - `tests/test_llm.py` — 6 passing checks.
2. **This guide** to all 8 assignments, so you know what each one builds and
   how the runnable pieces map onto it.

```bash
pip install -r requirements.txt     # scikit-learn + numpy
python tests/test_llm.py            # 6 checks
python rag_demo.py                  # see retrieval + grounded answers
python tokenize_demo.py             # English vs Hindi token counts
python summarizer.py --file some.txt --model extractive
# on your own machine, with a free key:
python summarizer.py --url https://example.com --model groq
```

## The 8 assignments

**1 — Building LLM Products.** Build a website summarizer that runs on a cloud
model (Groq/Gemini) *and* a local model (Ollama), then measure how prompt style
and temperature change the output. `summarizer.py` here is exactly this, minus
the key. Key ideas: a **system prompt** sets the role/format; **temperature**
trades focus (0.2) for creativity (1.0); **tokens** are billed per request.

**2 — Multimodal Chatbot with Gradio.** Wrap a model in a Gradio web UI that
takes text and images. `gradio` gives you `gr.ChatInterface(fn)`; `fn(message,
history)` calls the model and returns a reply. Multimodal = pass the image bytes
to a vision model (Gemini 1.5 Flash is free and multimodal).

**3 — Open-source Gen AI with Hugging Face.** Run open models locally with the
`transformers` library: `pipeline("text-generation", model="...")`. Teaches the
difference between **hosted APIs** and **open weights** you download and run.

**4 — LLM Showdown: evaluating models.** Give the same prompts to several models
and score them. The discipline here is **evaluation**: fixed test prompts, a
rubric (1–5), and a table — the same mindset as the prompt/temperature table in
Assignment 1.

**5 — Mastering RAG.** Retrieval-Augmented Generation: index your documents,
retrieve the most relevant chunks for a question, and let the model answer using
only those. `rag_demo.py` shows the shape with TF-IDF. The production version
swaps in:
- **embeddings** (e.g. `sentence-transformers`) instead of TF-IDF,
- a **vector database** (Chroma, FAISS) for fast nearest-neighbour search,
- an **LLM** for the final answer, with the retrieved chunks in its prompt.
RAG is how you make a model answer about *your* data without retraining it.

**6 — Fine-tuning frontier LLMs.** Adapt a hosted model (e.g. OpenAI/Gemini
fine-tuning) to your task with labelled examples. You upload a JSONL of
prompt→completion pairs; the provider trains a custom version.

**7 — Fine-tune an open-source model.** Same idea, but on weights you control,
usually with **LoRA** (train small adapter matrices instead of all the weights)
via `peft` + `transformers`. Needs a GPU (Google Colab's free tier works).

**8 — Autonomous Multi-Agent System (capstone).** Several LLM "agents" with
different roles (planner, researcher, writer) that pass messages and call tools
to finish a task. The pattern: a **loop** where each agent sees the shared state,
decides an action (answer, call a tool, or hand off), and updates the state —
frameworks like LangGraph or CrewAI formalise this, but it's a message loop at
heart.

## Honest status

- `summarizer.py`, `rag_demo.py`, `tokenize_demo.py` **run here** (offline
  backends) and the cloud/local code paths are written for when you add a key.
- Assignments 2–8 need keys, Ollama, or a GPU, so they're learned on your own
  machine / Colab. This guide gives you the concept and the exact library for
  each. No API keys are stored in this repo.

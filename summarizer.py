"""
Website summarizer (LLM course, Assignment 1).

Fetches a web page, strips the HTML down to readable text, and summarizes it.
It has pluggable backends:

  --model extractive   (default) a no-API, offline summarizer (TF-IDF sentence
                        ranking) so the pipeline runs anywhere with no key.
  --model groq         real Groq cloud call   (needs GROQ_API_KEY)
  --model gemini       real Gemini cloud call (needs GEMINI_API_KEY)
  --model ollama       local model via Ollama (needs ollama running)

Usage:
  python summarizer.py --url https://example.com
  python summarizer.py --file article.txt --model extractive
  python summarizer.py --url https://... --model groq

The cloud/local backends are the ones the course wants you to use; the
extractive backend is here so you can see the whole fetch->clean->summarize
flow working before you plug in a key.
"""
import argparse
import os
import re
import sys
from html.parser import HTMLParser

SYSTEM_PROMPT = (
    "You are a helpful assistant. Summarize the page as markdown with: "
    "a 3-line overview, then 5 key points as a bullet list, then one line "
    "on who the page is for."
)


# ---------- fetch ----------
def fetch_url(url: str) -> str:
    """Download a page. Uses requests if installed, else urllib (stdlib)."""
    try:
        import requests  # optional
        return requests.get(url, timeout=20,
                             headers={"User-Agent": "tutedude-study/1.0"}).text
    except ImportError:
        from urllib.request import Request, urlopen
        req = Request(url, headers={"User-Agent": "tutedude-study/1.0"})
        with urlopen(req, timeout=20) as r:  # noqa: S310 (study tool)
            return r.read().decode("utf-8", errors="ignore")


# ---------- clean ----------
class _TextExtractor(HTMLParser):
    """Collect visible text, skipping script/style/nav/footer (brief's ask)."""
    SKIP = {"script", "style", "nav", "footer", "head"}

    def __init__(self):
        super().__init__()
        self._skip_depth = 0
        self.chunks = []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data):
        if self._skip_depth == 0:
            text = data.strip()
            if text:
                self.chunks.append(text)


def clean_html(html: str) -> str:
    """Prefer BeautifulSoup if installed; otherwise use the stdlib parser."""
    try:
        from bs4 import BeautifulSoup  # optional
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "head"]):
            tag.decompose()
        text = soup.get_text(" ")
    except ImportError:
        parser = _TextExtractor()
        parser.feed(html)
        text = " ".join(parser.chunks)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str):
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if len(p.strip()) > 20]


# ---------- backends ----------
def extractive_summary(text: str, n: int = 5) -> str:
    """Offline summary: rank sentences by TF-IDF weight, keep the top n."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    import numpy as np

    sentences = split_sentences(text)
    if len(sentences) <= n:
        key_points = sentences
    else:
        tfidf = TfidfVectorizer(stop_words="english")
        matrix = tfidf.fit_transform(sentences)
        scores = np.asarray(matrix.sum(axis=1)).ravel()
        top_idx = sorted(np.argsort(scores)[-n:])        # keep original order
        key_points = [sentences[i] for i in top_idx]

    overview = " ".join(key_points[:3])
    bullets = "\n".join(f"- {s}" for s in key_points)
    return (f"### Overview\n{overview}\n\n"
            f"### Key points\n{bullets}\n\n"
            f"### Who it's for\nReaders interested in this page's main topic.")


def _llm_summary(text: str, model: str) -> str:
    """Real cloud/local backends. Coded as the course wants; needs a key/daemon."""
    user = f"{SYSTEM_PROMPT}\n\nPage text:\n{text[:8000]}"
    if model == "groq":
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("Set GROQ_API_KEY (console.groq.com, free).")
        import requests
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": "llama-3.1-8b-instant",
                  "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                               {"role": "user", "content": user}]},
            timeout=60)
        return resp.json()["choices"][0]["message"]["content"]
    if model == "gemini":
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY (aistudio.google.com, free).")
        import requests
        url = ("https://generativelanguage.googleapis.com/v1beta/models/"
               f"gemini-1.5-flash:generateContent?key={key}")
        resp = requests.post(url, json={"contents": [{"parts": [{"text": user}]}]},
                             timeout=60)
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    if model == "ollama":
        import requests
        resp = requests.post("http://localhost:11434/api/generate",
                             json={"model": "llama3.2", "prompt": user, "stream": False},
                             timeout=120)
        return resp.json()["response"]
    raise ValueError(f"unknown model {model!r}")


def summarize(text: str, model: str = "extractive") -> str:
    return extractive_summary(text) if model == "extractive" else _llm_summary(text, model)


# ---------- CLI ----------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Website summarizer")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", help="page URL to fetch and summarize")
    src.add_argument("--file", help="local .txt file to summarize (offline demo)")
    ap.add_argument("--model", default="extractive",
                    choices=["extractive", "groq", "gemini", "ollama"])
    args = ap.parse_args(argv)

    if args.url:
        text = clean_html(fetch_url(args.url))
    else:
        with open(args.file, encoding="utf-8") as f:
            text = f.read()

    print(summarize(text, args.model))


if __name__ == "__main__":
    sys.exit(main())

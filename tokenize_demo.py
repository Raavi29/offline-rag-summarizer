"""
Tokenization demo — LLM course, Assignment 1 (tokenization task).

Shows why the same sentence costs more tokens in Hindi than in English, which
directly affects API cost for Indian languages. Uses tiktoken if installed;
otherwise falls back to a simple byte-pair-ish heuristic so it still runs.

Run:  python tokenize_demo.py
"""

ENGLISH = "An API lets two programs talk to each other over the internet."
HINDI = "एक एपीआई दो प्रोग्रामों को इंटरनेट पर एक दूसरे से बात करने देता है।"


def count_tokens(text: str) -> int:
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except ImportError:
        # Heuristic: GPT-style BPE is roughly ~4 chars/token for English, but
        # for non-Latin scripts each character often becomes multiple tokens
        # because they fall outside the merged vocabulary. We approximate that
        # by counting bytes/3 for non-ASCII-heavy text.
        ascii_chars = sum(1 for c in text if ord(c) < 128)
        other_bytes = len(text.encode("utf-8")) - ascii_chars
        return round(ascii_chars / 4 + other_bytes / 2)


def main():
    en, hi = count_tokens(ENGLISH), count_tokens(HINDI)
    print(f"English : {en:3d} tokens  | {ENGLISH}")
    print(f"Hindi   : {hi:3d} tokens  | {HINDI}")
    print()
    print("Why the difference:")
    print("- Tokenizers are trained mostly on English, so English words map to")
    print("  one or few tokens. Devanagari characters fall outside those merges,")
    print("  so each character splits into several tokens.")
    print(f"- Here Hindi uses about {hi / max(en,1):.1f}x the tokens of English for")
    print("  the same meaning, so an API billed per token costs that much more")
    print("  for Hindi — something to budget for when building for Indian users.")


if __name__ == "__main__":
    main()

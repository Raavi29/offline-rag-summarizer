"""Command line: ask a question of a folder, or open a small question loop.

    python -m footnote ask "what is ...?" --docs ./sample_docs
    python -m footnote repl --docs ./sample_docs
"""
from __future__ import annotations

import argparse
import sys

from .answer import answer_question
from .index import Index
from .ingest import load_folder


def build(docs: str) -> Index:
    passages = load_folder(docs)
    if not passages:
        print(f"No readable documents found under {docs!r}.", file=sys.stderr)
        raise SystemExit(2)
    return Index(passages)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="footnote",
        description="Answer questions from your own documents, with sources.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ask", help="answer one question")
    a.add_argument("question")
    a.add_argument("--docs", default="sample_docs", help="folder of documents (default: sample_docs)")

    r = sub.add_parser("repl", help="ask questions one after another")
    r.add_argument("--docs", default="sample_docs")

    args = parser.parse_args(argv)
    index = build(args.docs)

    if args.cmd == "ask":
        print(answer_question(index, args.question).render())
        return 0

    print(f"Loaded {len(index.passages)} passages. Ask a question, or press Enter to quit.")
    while True:
        try:
            q = input("\n? ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        print(answer_question(index, q).render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

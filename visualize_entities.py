"""Serve a local spaCy entity visualization for one resume-like text."""

from __future__ import annotations

import argparse
from pathlib import Path

import spacy
from spacy import displacy

DEFAULT_TEXT = "David Kumar has 6 years of experience in Python and TensorFlow."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("resume_ner_model"))
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    nlp = spacy.load(args.model)
    print(f"Serving visualization at http://{args.host}:{args.port}")
    displacy.serve(nlp(args.text), style="ent", host=args.host, port=args.port)


if __name__ == "__main__":
    main()


"""Parse resume-like text with the trained custom NER model."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import spacy

DEFAULT_RESUMES = (
    "David Kumar has 6 years of experience in Python and TensorFlow. "
    "B.Tech from IIT Madras.",
    "Sneha Pillai is a Software Engineer at Microsoft. MBA from IIM Bangalore. "
    "Skills include Java and SQL.",
    "Proficient in React, Node.js and MongoDB. 3 years experience in web development.",
    "Rahul Menon completed BSc in Data Science from Anna University. "
    "Skilled in Keras and Tableau.",
)


def parse_resume(nlp, text: str) -> dict[str, list[str]]:
    """Group recognized entities by label."""
    grouped_entities: defaultdict[str, list[str]] = defaultdict(list)
    for entity in nlp(text).ents:
        grouped_entities[entity.label_].append(entity.text)
    return dict(grouped_entities)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("resume_ner_model"))
    parser.add_argument(
        "--text",
        action="append",
        help="Resume text to parse. Repeat this option to parse multiple texts.",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    nlp = spacy.load(args.model)
    texts = args.text or DEFAULT_RESUMES
    parsed_resumes = [parse_resume(nlp, text) for text in texts]

    for index, result in enumerate(parsed_resumes, start=1):
        print(f"Resume #{index}")
        print(json.dumps(result, indent=2))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(parsed_resumes, indent=2),
            encoding="utf-8",
        )
        print(f"Saved parsed resumes to {args.output}")


if __name__ == "__main__":
    main()


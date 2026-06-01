"""Inspect a resume CSV dataset and run standard spaCy NER on one sample."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import spacy


def clean_text(text: str) -> str:
    """Remove contact details and normalize whitespace for basic inspection."""
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", str(text))
    cleaned = re.sub(r"\S+@\S+", " ", cleaned)
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--spacy-model", default="en_core_web_lg")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = pd.read_csv(args.dataset)
    required_columns = {"Category", "Resume_str"}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    sample = str(data.iloc[0]["Resume_str"])
    print(f"Total resumes: {len(data)}")
    print(f"Columns: {list(data.columns)}")
    print("\nJob categories:")
    print(data["Category"].value_counts())
    print(f"\nOriginal sample:\n{sample[:300]}...")
    print(f"\nCleaned sample:\n{clean_text(sample)[:300]}...")

    nlp = spacy.load(args.spacy_model)
    print("\nEntities found by spaCy:")
    for entity in nlp(sample[:1_000]).ents:
        print(f"{entity.label_:15} -> {entity.text}")


if __name__ == "__main__":
    main()


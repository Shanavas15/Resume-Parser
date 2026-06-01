"""Train a small custom spaCy NER model for resume-like text."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import spacy
from spacy.tokens import DocBin
from spacy.training import Example
from spacy.util import compounding, minibatch

from training_data import TRAINING_DATA, validate_training_data

RANDOM_SEED = 42


def build_examples(nlp) -> list[Example]:
    """Convert the annotated examples into spaCy training examples."""
    return [
        Example.from_dict(nlp.make_doc(text), annotations)
        for text, annotations in TRAINING_DATA
    ]


def export_docbin(destination: Path) -> None:
    """Export annotations for optional spaCy CLI experiments."""
    nlp = spacy.blank("en")
    doc_bin = DocBin()
    for text, annotations in TRAINING_DATA:
        doc = nlp.make_doc(text)
        doc.ents = [
            doc.char_span(start, end, label=label, alignment_mode="strict")
            for start, end, label in annotations["entities"]
        ]
        doc_bin.add(doc)

    destination.parent.mkdir(parents=True, exist_ok=True)
    doc_bin.to_disk(destination)
    print(f"Saved training data to {destination}")


def train_model(epochs: int):
    """Train and return a custom English NER pipeline."""
    random.seed(RANDOM_SEED)
    nlp = spacy.blank("en")
    ner = nlp.add_pipe("ner")

    for _, annotations in TRAINING_DATA:
        for _, _, label in annotations["entities"]:
            ner.add_label(label)

    examples = build_examples(nlp)
    optimizer = nlp.initialize(lambda: examples)

    print(f"{'Epoch':>6} | {'Loss':>10}")
    print("-" * 20)
    for epoch in range(epochs):
        random.shuffle(examples)
        losses: dict[str, float] = {}
        batches = minibatch(examples, size=compounding(4.0, 32.0, 1.001))
        for batch in batches:
            nlp.update(batch, sgd=optimizer, drop=0.2, losses=losses)
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"{epoch:>6} | {losses.get('ner', 0.0):>10.2f}")

    return nlp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("resume_ner_model"))
    parser.add_argument("--docbin", type=Path, default=Path("data/train.spacy"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_training_data()
    export_docbin(args.docbin)

    model = train_model(args.epochs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.to_disk(args.output)
    print(f"Saved model to {args.output}")


if __name__ == "__main__":
    main()


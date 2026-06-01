"""Small annotated dataset for the resume-parser demonstration."""

from __future__ import annotations

from collections.abc import Sequence

import spacy

Annotation = tuple[int, int, str]
TrainingExample = tuple[str, dict[str, list[Annotation]]]

TRAINING_DATA: list[TrainingExample] = [
    (
        "John Smith has 3 years of experience in Python and Machine Learning.",
        {
            "entities": [
                (0, 10, "NAME"),
                (15, 22, "EXPERIENCE"),
                (40, 46, "SKILL"),
                (51, 67, "SKILL"),
            ],
        },
    ),
    (
        "Priya Nair completed B.Tech in Computer Science from NIT Calicut.",
        {
            "entities": [
                (0, 10, "NAME"),
                (21, 27, "EDUCATION"),
                (31, 47, "EDUCATION"),
                (53, 64, "COLLEGE"),
            ],
        },
    ),
    (
        "Skilled in TensorFlow, Keras, and SQL with 3 years of experience.",
        {
            "entities": [
                (11, 21, "SKILL"),
                (23, 28, "SKILL"),
                (34, 37, "SKILL"),
                (43, 50, "EXPERIENCE"),
            ],
        },
    ),
    (
        "Rahul Sharma is a Data Scientist with 5 years experience in NLP and Deep Learning.",
        {
            "entities": [
                (0, 12, "NAME"),
                (18, 32, "DESIGNATION"),
                (38, 45, "EXPERIENCE"),
                (60, 63, "SKILL"),
                (68, 81, "SKILL"),
            ],
        },
    ),
    (
        "MBA from IIM Ahmedabad with expertise in Finance and Banking.",
        {
            "entities": [
                (0, 3, "EDUCATION"),
                (9, 22, "COLLEGE"),
                (41, 48, "SKILL"),
                (53, 60, "SKILL"),
            ],
        },
    ),
    (
        "Sara Johnson worked as Software Engineer at Google for 4 years.",
        {
            "entities": [
                (0, 12, "NAME"),
                (23, 40, "DESIGNATION"),
                (44, 50, "COMPANY"),
                (55, 62, "EXPERIENCE"),
            ],
        },
    ),
    (
        "Proficient in React, Node.js, MongoDB and Docker.",
        {
            "entities": [
                (14, 19, "SKILL"),
                (21, 28, "SKILL"),
                (30, 37, "SKILL"),
                (42, 48, "SKILL"),
            ],
        },
    ),
    (
        "BSc in Data Science from Anna University. 2 years experience in SQL and Tableau.",
        {
            "entities": [
                (0, 3, "EDUCATION"),
                (7, 19, "EDUCATION"),
                (25, 40, "COLLEGE"),
                (42, 49, "EXPERIENCE"),
                (64, 67, "SKILL"),
                (72, 79, "SKILL"),
            ],
        },
    ),
]


def validate_training_data(
    training_data: Sequence[TrainingExample] = TRAINING_DATA,
) -> None:
    """Raise an error when an entity is not aligned to spaCy token boundaries."""
    nlp = spacy.blank("en")
    for text, annotations in training_data:
        doc = nlp.make_doc(text)
        for start, end, label in annotations["entities"]:
            span = doc.char_span(start, end, label=label, alignment_mode="strict")
            if span is None:
                selected_text = text[start:end]
                raise ValueError(
                    f"Misaligned {label} annotation {selected_text!r} "
                    f"at ({start}, {end}) in {text!r}",
                )


"""Validation checks for the custom resume-parser training data."""

from training_data import TRAINING_DATA, validate_training_data


def test_training_annotations_align_to_tokens() -> None:
    validate_training_data()


def test_training_examples_are_not_empty() -> None:
    assert TRAINING_DATA


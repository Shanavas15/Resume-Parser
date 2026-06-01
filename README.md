# Resume Parser

This project trains a small custom spaCy named-entity recognition model for
resume-like text. It recognizes names, skills, experience, education,
colleges, companies, and designations.

## Installation

```powershell
pip install -r requirements.txt
```

## Train And Parse

```powershell
python train.py
python parse_resumes.py --output parsed_resumes.json
python visualize_entities.py --text "David Kumar has 6 years of experience in Python."
```

The training set is intentionally small and suitable for demonstrating the
workflow only. A production parser needs a larger, representative, reviewed
dataset with separate training and evaluation samples.

## Optional Dataset Inspection

The original exploratory script loaded a larger resume dataset and inspected a
sample with `en_core_web_lg`. To run the maintained version:

```powershell
python -m spacy download en_core_web_lg
python inspect_dataset.py path\to\Resume.csv
```

## Files

| File | Purpose |
| --- | --- |
| `training_data.py` | Example annotations and alignment validation |
| `train.py` | Export training data and train the custom NER model |
| `parse_resumes.py` | Parse text and optionally export JSON |
| `inspect_dataset.py` | Inspect a larger CSV dataset with a standard spaCy model |
| `visualize_entities.py` | Start an optional local entity visualization server |
| `config.cfg` | spaCy CLI configuration retained for experimentation |

Generated models, parsed JSON files, virtual environments, and raw datasets are
ignored by Git.


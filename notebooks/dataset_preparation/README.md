# Dataset Preparation Pipeline

This directory contains Jupyter notebooks for preparing, processing, and validating the **HaluBench** hallucination detection dataset for use in the DhadDahl pipeline.

## Overview

The dataset preparation pipeline transforms raw HaluBench data into clean, balanced, and multilingual training/evaluation datasets. The process includes:

1. **Translation** to multiple languages (especially Arabic)
2. **Mixing and Splitting** into train/val/test sets
3. **Preparing Final Testing Set** for data quality and consistency

## Directory Structure

```
dataset_preparation/
├── README.md                          # This file
├── translating-halubench.ipynb        # Translate dataset to Arabic
├── mixing-splitting-halubench.ipynb   # Merge and split into train/val/test
└── final-testing-halubench.ipynb      # Prepares remaining final dataset
```

## Dataset: HaluBench

**HaluBench** is a comprehensive benchmark for hallucination detection with:

- **14,000+** samples across multiple domains
- **Binary labels**: PASS (hallucination-free) / FAIL (contains hallucination)
- **Single languages**: English
- **Diverse sources**: QA, factual consistency, temporal reasoning

**Citation:** HaluBench: A Large-Scale Hallucination Detection Benchmark (original paper)

## Notebooks

### 1. `translating-halubench.ipynb`

**Purpose:** Translate HaluBench dataset from English to Arabic (and other languages if needed).

**Key Steps:**

- Load original English HaluBench dataset
- Translate passages, questions, and answers while preserving structure
- Save translated datasets per language

**Inputs:**

- Original HaluBench JSON/CSV in English
- Translation model configurations

**Outputs:**

- Translated dataset files per language:
  - `halubench_arabic.csv` (Arabic)

**Example Usage:**

```python
# Inside notebook
translator = TranslationPipeline(
    source_language="en",
    target_languages=["ar"]
)

dataset_ar = translator.translate(
    dataset_path="raw_halubench.json",
    target_lang="ar",
    batch_size=32
)

# Outputs: halubench_ar.json with format:
# {
#   "id": "halueval-1234",
#   "passage": "النص المترجم...",
#   "question": "السؤال المترجم...",
#   "answer": "الإجابة المترجمة...",
#   "label": "PASS" or "FAIL",
#   "language": "ar",
#   "source_ds": "halubench"
# }
```

**Notes:**

- Translation preserves PASS/FAIL labels (no semantic changes)
- Domain-specific terms handled carefully
- Quality-of-life improvements: confidence scores, error detection

### 2. `mixing-splitting-halubench.ipynb`

**Purpose:** Combine translated datasets and split into train/validation/test sets.

**Key Steps:**

- Load all language variants (English & Arabic)
- Merge datasets with proper deduplication
- Balance dataset (ensure similar PASS/FAIL ratio)
- Split into train/val/test with stratification:
  - **Train**: 70% (1,400 samples)
  - **Val**: 15% (300 samples)
  - **Test**: 15% (300 samples)
- Ensure stratified source distribution across splits
- Balance dataset language distribution
- Some rows were intentionally saved with English context + Arabic answer or Arabic context + English answer
- Save splits as CSV for compatibility

**Inputs:**

- Datasets from both languages
- Desired split ratios (default: 70/15/15)
- Stratification criteria

**Outputs:**

- `train.csv` - Training dataset
- `val.csv` - Validation dataset
- `test.csv` - Test dataset

**Example Usage:**

```python
# Inside notebook
dataset_mixer = DatasetMixer()

# Load all language variants
datasets = {
    "en": load_json("halubench_en.json"),
    "ar": load_json("halubench_ar.json"),
    "de": load_json("halubench_de.json"),
}

# Mix and split
train, val, test = dataset_mixer.mix_and_split(
    datasets=datasets,
    train_ratio=0.60,
    val_ratio=0.20,
    test_ratio=0.20,
    stratify_by="label",  # Ensure balanced PASS/FAIL
    random_state=42
)

# Save as CSV
train.to_csv("../../dataset/train.csv", index=False)
val.to_csv("../../dataset/val.csv", index=False)
test.to_csv("../../dataset/test.csv", index=False)

# Output format:
# id,label,source_ds,passage,question,answer,language
# halueval-1234,PASS,halubench,"The sky...",What color...,The sky...,en
# halubench-5678,FAIL,halubench,"قال...",السؤال...,الإجابة...,ar
```

**Splitting Strategy:**

- **Stratification**: Balanced PASS/FAIL across all splits
- **Stratification**: Balanced English/Arabic across all splits
- **Source Distribution**: Similar source ratios in each split
- **Random Seed**: 42 (for reproducibility)
- **Deduplication**: Remove duplicate samples across datasets

**Output CSV Format:**

```csv
id,label,source_ds,passage,question,answer,language
halueval-1262,PASS,halueval,"Howard Phillips Lovecraft...",Who died at...,Howard Phillips Lovecraft,en
halubench-5001,FAIL,halubench,"قال الرجل...",أين يسكن...,يسكن في باريس,ar
```

### 3. `final-testing-halubench.ipynb`

**Purpose:** Prepare dataset for final overall evaluation.

**Key Steps:**

- Load train/val/test splits
- Load full English and Arabic datasets
- Remove train/val/test rows from English and Arabic datasets
- Remove duplicate rows between English and Arabic prioritizing Arabic (since it is the smaller dataset)
- Prepare a final evaluation dataset with balanced language, balanced label, preserved source distribution

**Inputs:**

- train.csv, val.csv, test.csv from previous step
- hulubench_english.csv, halubench_arabic.csv

**Outputs:**

- eval.csv
- eval.json

**Example Usage:**

```python
# Inside notebook
validator = DatasetValidator()

# Load splits
splits = {
    "train": pd.read_csv("../../dataset/train.csv"),
    "val": pd.read_csv("../../dataset/val.csv"),
    "test": pd.read_csv("../../dataset/test.csv"),
}

# Validate quality
report = validator.validate(splits)

print(f"Total samples: {report['total_samples']}")
print(f"PASS/FAIL ratio: {report['label_distribution']}")
print(f"Language distribution: {report['language_distribution']}")
print(f"Missing values: {report['missing_values']}")
print(f"Duplicates found: {report['duplicates']}")
print(f"Validation status: {'✓ PASSED' if report['is_valid'] else '✗ FAILED'}")

# End-to-end test with detector
detector = HallucinationDetector()
sample_idx = 0
sample = splits['test'].iloc[sample_idx]

result = detector.detect(
    query=sample['question'],
    context=sample['passage'],
    answer=sample['answer'],
    language=sample['language']
)

print(f"Sample inference result: {result}")
```

**Quality Report Output:**

```json
{
  "total_samples": 2000,
  "train_samples": 1200,
  "val_samples": 400,
  "test_samples": 400,
  "label_distribution": {
    "PASS": 1000,
    "FAIL": 1000
  },
  "language_distribution": {
    "en": 1200,
    "ar": 800
  },
  "missing_values": 0,
  "duplicates": 0,
  "is_valid": true,
  "validation_status": "PASSED"
}
```

## Pipeline Workflow

```
Raw HaluBench (English)
         ↓
[1] translating-halubench.ipynb
         ↓
Translated datasets (English, Arabic, German...)
         ↓
[2] mixing-splitting-halubench.ipynb
         ↓
train.csv (60%) | val.csv (20%) | test.csv (20%)
         ↓
[3] final-testing-halubench.ipynb
         ↓
✓ Final evaluation for overall performance
```

## Best Practices

- **Reproducibility**: Keep random seeds fixed (42) across all notebooks
- **Quality Over Quantity**: Better to have 2,000 high-quality samples than 10,000 poor-quality ones
- **Language Balance**: Maintain similar language distribution in all splits
- **Version Control**: Track dataset versions and preprocessing changes

## Troubleshooting

**Issue**: Translation out of memory

- **Solution**: Reduce batch size in `translating-halubench.ipynb` (try 16 or 8)

**Issue**: Language detection failures

- **Solution**: Ensure UTF-8 encoding and run language detection validation

**Issue**: Duplicate samples across splits

- **Solution**: Verify deduplication in `mixing-splitting-halubench.ipynb`

**Issue**: Unbalanced PASS/FAIL ratio

- **Solution**: Enable stratification in mixing notebook

## References

- HaluBench Paper: [Link to original paper]
- HuggingFace Datasets: https://huggingface.co/docs/datasets/
- Helsinki-NLP Tatoeba: https://huggingface.co/Helsinki-NLP
- DhadDahl Pipeline: See `../../pipeline.py`

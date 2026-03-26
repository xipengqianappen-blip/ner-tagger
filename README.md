# NER Tagger 🏷️

A lightweight Named Entity Recognition (NER) system built with PyTorch and HuggingFace Transformers, using `prajjwal1/bert-tiny` (~17MB) — optimized for Apple Silicon with limited memory.

## Features

- Fine-tune BERT-tiny on custom NER datasets (CoNLL-2003 format)
- MPS (Metal Performance Shaders) acceleration for Apple Silicon
- Support for BIO tagging scheme
- Batch inference with entity span extraction
- Memory-efficient: runs comfortably on 8GB M1 Macs

## Supported Entity Types

| Tag | Description |
|-----|-------------|
| PER | Person names |
| ORG | Organizations |
| LOC | Locations |
| MISC | Miscellaneous entities |

## Installation

```bash
git clone https://github.com/yourusername/ner-tagger.git
cd ner-tagger
pip install -r requirements.txt
```

## Quick Start

### Training

```bash
python src/train.py --config configs/default.yaml
```

### Inference

```python
from src.predict import NERPredictor

predictor = NERPredictor("checkpoints/best_model")
entities = predictor.predict("Apple CEO Tim Cook announced new products in San Francisco.")
print(entities)
# [{'text': 'Apple', 'label': 'ORG', 'start': 0, 'end': 5},
#  {'text': 'Tim Cook', 'label': 'PER', 'start': 10, 'end': 18},
#  {'text': 'San Francisco', 'label': 'LOC', 'start': 49, 'end': 62}]
```

### Evaluation

```bash
python src/evaluate.py --model_path checkpoints/best_model --data_path data/test.txt
```

## Project Structure

```
ner-tagger/
├── configs/
│   └── default.yaml          # Training configuration
├── data/
│   ├── sample_train.txt      # Sample training data (CoNLL format)
│   └── sample_val.txt        # Sample validation data
├── src/
│   ├── dataset.py            # Dataset and tokenization with label alignment
│   ├── model.py              # Token classification model
│   ├── train.py              # Training loop
│   ├── evaluate.py           # Evaluation (seqeval metrics)
│   ├── predict.py            # Inference pipeline with entity extraction
│   └── utils.py              # Utility functions
├── tests/
│   └── test_ner.py           # Unit tests
├── requirements.txt
└── README.md
```

## Model

Uses `prajjwal1/bert-tiny` (~17MB, 2 layers, 128 hidden size) — one of the smallest BERT variants available. Perfect for learning and prototyping NER on resource-constrained devices.

## Data Format

CoNLL-2003 style, one token per line, blank line between sentences:

```
Apple   B-ORG
CEO     O
Tim     B-PER
Cook    I-PER
lives   O
in      O
California  B-LOC
.       O

```

## License

MIT

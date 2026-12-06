# Datasets

Raw feature pickles are **not** shipped in this repository. Place pre-extracted
features under `data/raw/<dataset>/` (or point the `SPIKEGCF_DATA` environment
variable at another directory).

## Directory layout

```
data/raw/
├── IEMOCAP/
│   ├── Speakers.pkl          # speakers, labels, pool/test split metadata
│   ├── TextFeatures.pkl
│   ├── AudioFeatures.pkl
│   └── VisualFeatures.pkl
└── MELD/
    ├── Speakers.pkl
    ├── TextFeatures.pkl
    ├── AudioFeatures.pkl
    └── VisualFeatures.pkl
```

## File format

Each `*Features.pkl` maps a dialogue ID to a per-utterance feature matrix
`[num_utterances, width]`. `Speakers.pkl` carries per-utterance speaker IDs and
emotion labels, plus the fixed pool/test dialogue split.

| Dataset  | Classes |
|----------|---------|
| MELD     | neutral, surprise, fear, sadness, joy, disgust, anger |
| IEMOCAP  | happiness, sadness, neutral, anger, excitement, frustration |

## Splits

Fixed dialogue-level splits are checked in under
[`configs/splits/`](../configs/splits/). Validation dialogues are carved from the
training pool using `split_seed` and `valid_fraction`; the test split is held out
and must not be used for model selection.

## Optional features

- `legacy_features`: concatenation of released legacy slots (see
  `spikegcf/data/legacy_features.py`).
- `text_features`: separately extracted contextual text features and their
  provenance manifest (see `spikegcf/data/feature_overrides.py`).

Checkpoint weights are downloaded separately; see the top-level README.

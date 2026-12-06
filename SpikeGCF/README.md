# SpikeGCF

Spiking Graph / Conversation Fusion network for multimodal emotion recognition
on **MELD** and **IEMOCAP**. This repository is the cleaned, lightweight open-source
edition of the SpikeGCF / MCN-SNN codebase: core models, SNN operators, data
pipeline, training/evaluation engine, configs and reusable tools. Historical
experiment runs, source snapshots, logs, predictions and archive metadata are
kept out of the public branch (see *Archive & reproduction* below).

## Repository layout

```
SpikeGCF/
├── spikegcf/                  # installable Python package
│   ├── paths.py               # repository / data root resolution (SPIKEGCF_DATA)
│   ├── models/                # main reference SNN and shared multi-step LIF operators
│   ├── losses/                # classification & multimodal regularizer losses
│   ├── data/                  # feature store, subsets, collate, feature overrides
│   ├── engine/                # training / evaluation engine
│   └── utils/                 # transfer init, projection fit
├── configs/
│   ├── main/                  # main model configs (IEMOCAP, MELD)
│   └── splits/               # fixed dialogue-level train/valid/test splits
├── scripts/                   # train / eval entrypoint shell scripts
├── tools/                     # run summarization, plotting, checkpoint download
├── data/                      # dataset preparation notes (raw features are not shipped)
├── tests/                     # smoke tests (no dataset/checkpoint required)
├── requirements.txt
├── .gitignore
└── LICENSE
```

## Installation

Python 3.11 recommended (verified on Python 3.11 / CUDA 11.8 / RTX 4060 Ti).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate ; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Install PyTorch matching your CUDA build (see the index note in `requirements.txt`).
Optional extras (visual reference module, plotting) are listed as commented dependencies in `requirements.txt`.

## Data preparation

Raw feature pickles are **not** tracked. Place them under `data/raw/<dataset>/`
or set the `SPIKEGCF_DATA` environment variable. See [`data/README.md`](data/README.md)
for the expected files, format and class sets.

## Quick start

Train from a config:

```bash
bash scripts/train.sh configs/main/iemocap.json
bash scripts/train.sh configs/main/meld.json
```

Evaluate a completed run (reads its saved checkpoint):

```bash
bash scripts/eval.sh outputs/<run-dir>
```

Summarize completed runs (reads `manifest.json` / `best_valid.json` /
`test_metrics.json`; never selects on test F1):

```bash
python tools/summarize_runs.py --root outputs
```

Plot per-epoch F1 from a run's `epochs.jsonl`:

```bash
python tools/plot_metrics.py outputs/<run-dir>
```

## Configuration

Each config is a JSON file consumed by `spikegcf.engine.trainer`. Common keys:

| Key | Meaning |
|-----|---------|
| `dataset` | `IEMOCAP` or `MELD` |
| `output` | run output directory (relative to repository root; git-ignored) |
| `split` | split file under `configs/splits/` |
| `seed`, `split_seed`, `valid_fraction` | RNG and validation-carve-out controls |
| `architecture` | fixed to the main reference model (`reference`) |
| `model` | per-model hyperparameters (dim, layers, steps, heads, dropout, ...) |
| `selection_split` | `valid` (validation-selected) or `test` (test-selected protocol) |
| `evaluation_weights` | `ema` or `raw` weights for evaluation |

## Model

This edition ships the main reference model only:
`ReferenceContextSNN` (`spikegcf/models/reference_context_snn.py`), a
channel-wise local–context fusion hybrid with signed-current LIF modulation and a
multistream cross-modal interaction. The shared multi-step LIF operator lives in
`efficient_snn.py`. Ablation and alternative architecture variants are not
included in this public branch.

## Tests

```bash
pytest tests/ -q
```

The smoke test instantiates the backbone SNN and runs a forward pass on random
tensors; it does not require a dataset or checkpoint.

## Attribution

The upstream SpikEmo baseline is MIT, Copyright (c) 2024 Yu-xm; see LICENSE.

## Archive & reproduction

This public branch intentionally excludes: training runs and logs, per-run source
snapshots, prediction `.npz` files, experiment reports, archive backup metadata,
and checkpoints. The full experiment snapshot (all historical runs, multi-seed
results, diagnostic scripts and archive manifests) is preserved in the offline
release archive, not in this lightweight code branch.

> **Status note.** This branch packages only the main training/evaluation path
> for the reference model; alternative architecture variants, single-factor
> control arms and their configs are kept in the offline experiment archive, not
> in this lightweight code branch.

## Citation

```bibtex
@inproceedings{spikegcf2026,
  title   = {SpikeGCF: Spiking Conversation Fusion for Multimodal Emotion Recognition},
  author  = {},
  booktitle = {},
  year    = {2026}
}
```

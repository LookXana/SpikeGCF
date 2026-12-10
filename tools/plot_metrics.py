#!/usr/bin/env python
# Plot per-epoch validation/test F1 from a run epochs.jsonl (optional: matplotlib).
# Usage: python tools/plot_metrics.py outputs/<run-dir>
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Plot run metrics")
    ap.add_argument("run", help="run directory containing epochs.jsonl")
    ap.add_argument("--out", help="save figure to this path (optional)")
    args = ap.parse_args()

    epochs = []
    for line in (Path(args.run) / "epochs.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            epochs.append(json.loads(line))
    if not epochs:
        raise SystemExit("No epochs.jsonl records found")

    import matplotlib
    if args.out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [e["epoch"] for e in epochs]
    fig, ax = plt.subplots(figsize=(7, 4))
    if "valid" in epochs[0]:
        ax.plot(x, [e["valid"]["weighted_f1"] for e in epochs], label="valid W-F1")
        ax.plot(x, [e["valid"]["macro_f1"] for e in epochs], label="valid M-F1")
    if "test" in epochs[0]:
        ax.plot(x, [e["test"]["weighted_f1"] for e in epochs], "--", label="test W-F1")
    ax.set_xlabel("epoch")
    ax.set_ylabel("F1 (%)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if args.out:
        fig.savefig(args.out, dpi=150)
    else:
        plt.show()


if __name__ == "__main__":
    main()

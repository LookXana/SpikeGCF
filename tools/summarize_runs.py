#!/usr/bin/env python
# Summarize completed training runs under outputs/ without selecting on test F1.
# Reads each run manifest.json, best_valid.json and (if present) test_metrics.json
# and prints a compact table. Test metrics are reported only when already written;
# this tool never runs evaluation.
import argparse
import json
from pathlib import Path


def _load(path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def summarize(root):
    rows = []
    for manifest in sorted(root.glob("*/manifest.json")):
        run_dir = manifest.parent
        manifest_data = _load(manifest) or {}
        best_valid = _load(run_dir / "best_valid.json") or {}
        test_metrics = _load(run_dir / "test_metrics.json") or {}
        cfg = manifest_data.get("config", {})
        valid = best_valid.get("valid", {})
        rows.append(dict(
            run=run_dir.relative_to(root),
            dataset=cfg.get("dataset", "?"),
            architecture=cfg.get("architecture", "?"),
            status=manifest_data.get("status", "?"),
            best_epoch=manifest_data.get("best_epoch", best_valid.get("epoch", "-")),
            valid_wf1=valid.get("weighted_f1", "-"),
            valid_mf1=valid.get("macro_f1", "-"),
            test_wf1=test_metrics.get("weighted_f1", "-"),
            test_mf1=test_metrics.get("macro_f1", "-"),
        ))
    return rows


def main():
    ap = argparse.ArgumentParser(description="Summarize completed SpikeGCF runs")
    ap.add_argument("--root", default="outputs", help="runs root directory")
    args = ap.parse_args()
    rows = summarize(Path(args.root))
    if not rows:
        print(f"No runs found under {args.root}")
        return
    headers = ["run", "dataset", "architecture", "status", "best_epoch",
               "valid_wf1", "valid_mf1", "test_wf1", "test_mf1"]
    print("\t".join(headers))
    for r in rows:
        print("\t".join(str(r[h]) for h in headers))


if __name__ == "__main__":
    main()

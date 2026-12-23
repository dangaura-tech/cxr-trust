#!/usr/bin/env python
"""Subgroup audit of saved predictions: AUROC, miss rate, false-alarm rate and calibration bias per group.

Operating thresholds are chosen on the validation split stored in the same file and shared by all groups.

Example:
    python tools/evaluate.py --checkpoint runs/chexpert_densenet121/best.pth --save-logits results/logits.npz
    python tools/audit.py --logits results/logits.npz --by sex age view --out results/audit.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cxrtrust.metrics import best_f1_thresholds  # noqa: E402
from cxrtrust.report import sigmoid  # noqa: E402
from cxrtrust.subgroups import age_bands, subgroup_audit, worst_gaps  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logits", required=True, help=".npz written by evaluate.py --save-logits")
    p.add_argument("--by", nargs="+", choices=["sex", "age", "view"], default=["sex", "age"])
    p.add_argument("--threshold", type=float, default=None, help="fixed threshold (default: best validation F1)")
    p.add_argument("--min-count", type=int, default=10, help="positives and negatives needed to report an AUROC")
    p.add_argument("--top", type=int, default=5, help="number of largest miss-rate gaps to list")
    p.add_argument("--out", default=None, help="write all rows to this CSV")
    args = p.parse_args()

    data = np.load(args.logits)
    labels, probs = data["labels"].tolist(), sigmoid(data["logits"])
    if args.threshold is None:
        thresholds = best_f1_thresholds(sigmoid(data["val_logits"]), data["val_targets"])
    else:
        thresholds = np.full(len(labels), args.threshold)

    tables = []
    for name in args.by:
        if f"meta_{name}" not in data:
            print(f"no '{name}' metadata in {args.logits}, skipped")
            continue
        groups = data[f"meta_{name}"]
        rows = subgroup_audit(probs, data["targets"], age_bands(groups) if name == "age" else groups, labels,
                              thresholds, args.min_count)  # fmt: skip
        if not rows:
            print(f"'{name}' is missing for every image, skipped")
            continue
        table = pd.DataFrame(rows)
        table.insert(0, "attribute", name)
        tables.append(table)
        print(f"\n== {name} ==")
        cols = ["finding", "group", "n", "positives", "auroc", "auroc_low", "auroc_high", "fnr", "fpr",
                "calibration_bias", "p_adjusted"]  # fmt: skip
        print(table[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        for r in worst_gaps(rows, "fnr_gap", args.top):
            detail = f"FNR {r['fnr']:.3f}, {r['fnr_gap']:+.3f} vs rest, {r['positives']} positives"
            print(f"  missed more often: {r['finding']} in {r['group']} ({detail})")
    if not tables:
        raise SystemExit("nothing to audit: re-run evaluate.py with --save-logits on a CSV with demographics")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pd.concat(tables).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()

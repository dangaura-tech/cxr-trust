#!/usr/bin/env python
"""Is model A really better than model B? Paired AUROC comparison on the same test images.

Per finding: DeLong confidence intervals and the paired DeLong test with Holm correction. For the
macro average: a bootstrap over patients, which respects repeated images of the same patient.

Example:
    python tools/compare.py --a results/densenet.npz --b results/convnext.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cxrtrust.statistics import auroc_ci, cluster_bootstrap, holm, paired_auroc_test  # noqa: E402


def fast_auroc(y: np.ndarray, s: np.ndarray) -> float:
    m, n = int(y.sum()), int((~y).sum())
    return float((rankdata(s)[y].sum() - m * (m + 1) / 2) / (m * n)) if m and n else float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True, help=".npz written by evaluate.py --save-logits")
    p.add_argument("--b", required=True)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    a, b = np.load(args.a), np.load(args.b)
    if a["labels"].tolist() != b["labels"].tolist() or not np.array_equal(a["targets"], b["targets"]):
        raise SystemExit("the two files do not contain the same test images and findings")
    y, la, lb = a["targets"] > 0.5, a["logits"], b["logits"]
    usable = [k for k in range(y.shape[1]) if min(y[:, k].sum(), (~y[:, k]).sum()) >= 2]
    if not usable:
        raise SystemExit("no finding has at least two positives and two negatives")
    tests = [paired_auroc_test(y[:, k], la[:, k], lb[:, k]) for k in usable]
    adjusted = holm(np.array([t["p_value"] for t in tests]))
    print(f"{'finding':<28}{'A [95% CI]':<24}{'B [95% CI]':<24}{'A - B':>8}{'p (Holm)':>10}")
    for k, t, q in zip(usable, tests, adjusted, strict=True):
        cells = ["{:.3f} [{:.3f}, {:.3f}]".format(*auroc_ci(y[:, k], s[:, k])) for s in (la, lb)]
        print(f"{a['labels'][k]:<28}{cells[0]:<24}{cells[1]:<24}{t['difference']:>+8.3f}{q:>10.3g}")

    def macro_difference(idx: np.ndarray) -> float:
        d = [fast_auroc(y[idx, k], la[idx, k]) - fast_auroc(y[idx, k], lb[idx, k]) for k in usable]
        return float(np.mean(d))  # nan (replicate dropped) if a finding lost all its positives

    clusters = a["meta_patient_id"] if "meta_patient_id" in a else np.arange(len(y))
    low, high = cluster_bootstrap(macro_difference, clusters, args.n_boot, seed=args.seed)
    unit = "patients" if "meta_patient_id" in a else "images (no patient ids stored)"
    print(f"\nmacro AUROC difference A - B: {macro_difference(np.arange(len(y))):+.4f} "
          f"[{low:+.4f}, {high:+.4f}], bootstrap over {unit}")  # fmt: skip


if __name__ == "__main__":
    main()

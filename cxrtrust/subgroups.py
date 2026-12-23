"""Subgroup audit: does the classifier fail more often for some patients than for others?

A good average can hide systematic under-diagnosis of a subgroup (Seyyed-Kalantari et al.,
Nature Medicine 2021). For each finding and each group (sex, age band, view position) the
audit reports discrimination (AUROC with a DeLong interval), the miss rate and false-alarm
rate at *one shared operating threshold*, and the calibration bias (mean predicted probability
minus prevalence). Every group is then compared with all remaining images.

A gap is a reason to investigate, not proof of bias: groups may differ in disease severity,
prevalence, label quality or acquisition.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .statistics import auroc_ci, holm, unpaired_auroc_test

AGE_BINS = (0, 40, 60, 80)
MISSING = ("", "nan", "none", "unknown")


def age_bands(age: np.ndarray, bins: Sequence[int] = AGE_BINS) -> np.ndarray:
    """Age in years -> ``"40-59"``-style bands; missing ages become an empty string."""
    age = np.asarray(age, float)
    names = [f"{lo}-{hi - 1}" for lo, hi in zip(bins[:-1], bins[1:], strict=True)] + [f"{bins[-1]}+"]
    idx = np.digitize(np.nan_to_num(age, nan=-1.0), bins) - 1
    return np.array([names[i] if i >= 0 else "" for i in idx], dtype=str)


def _rate(event: np.ndarray, given: np.ndarray) -> float:
    return float(event[given].mean()) if given.any() else float("nan")


def subgroup_audit(
    probs: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    labels: Sequence[str],
    thresholds: np.ndarray,
    min_count: int = 10,
) -> List[Dict]:
    """One row per (finding, group).

    ``thresholds`` holds one operating point per finding and must come from validation data. Images
    with a missing group are excluded. AUROC and its test need ``min_count`` positives and negatives
    in the group and in the rest, otherwise they are ``nan``. p-values are Holm-adjusted over all rows.
    """
    groups = np.asarray(groups).astype(str)
    known = np.array([g.strip().lower() not in MISSING for g in groups], dtype=bool)
    probs, y_all, groups = np.asarray(probs)[known], np.asarray(targets)[known] > 0.5, groups[known]
    rows: List[Dict] = []
    for k, name in enumerate(labels):
        p, y = probs[:, k], y_all[:, k]
        flagged = p >= thresholds[k]
        for g in np.unique(groups):
            a = groups == g
            b = ~a
            row = {
                "finding": name, "group": str(g), "n": int(a.sum()), "positives": int(y[a].sum()),
                "auroc": float("nan"), "auroc_low": float("nan"), "auroc_high": float("nan"),
                "fnr": _rate(~flagged, a & y), "fpr": _rate(flagged, a & ~y),
                "calibration_bias": float(p[a].mean() - y[a].mean()),
                "auroc_gap": float("nan"), "p_value": float("nan"),
            }  # fmt: skip
            row["fnr_gap"] = row["fnr"] - _rate(~flagged, b & y)
            row["fpr_gap"] = row["fpr"] - _rate(flagged, b & ~y)
            need = max(min_count, 2)
            if min(y[a].sum(), (~y[a]).sum()) >= need:
                row["auroc"], row["auroc_low"], row["auroc_high"] = auroc_ci(y[a], p[a])
                if min(y[b].sum(), (~y[b]).sum()) >= need:
                    test = unpaired_auroc_test(y[a], p[a], y[b], p[b])
                    row["auroc_gap"], row["p_value"] = test["difference"], test["p_value"]
            rows.append(row)
    for row, adj in zip(rows, holm(np.array([r["p_value"] for r in rows])), strict=True):
        row["p_adjusted"] = float(adj)
    return rows


def worst_gaps(rows: List[Dict], key: str = "fnr_gap", top: int = 5) -> List[Dict]:
    """Rows with the largest positive gap, i.e. the groups most disadvantaged on ``key``."""
    valid = [r for r in rows if not np.isnan(r[key]) and r[key] > 0]
    return sorted(valid, key=lambda r: -r[key])[:top]

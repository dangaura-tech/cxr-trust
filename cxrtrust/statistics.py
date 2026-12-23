"""Statistical inference for AUROC: DeLong confidence intervals, paired and unpaired tests.

An AUROC without an interval says little when a finding has only a few dozen positives. This
module implements the non-parametric variance estimate of DeLong et al. (1988) with the
mid-rank algorithm of Sun & Xu (2014), which is O(n log n) and exact in the presence of ties.

DeLong assumes independent images. When patients contribute several radiographs, use
:func:`cluster_bootstrap`, which resamples whole patients.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy.stats import norm, rankdata


def delong_covariance(targets: np.ndarray, *scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """AUROC of each score vector on the same images, and the covariance matrix of the estimates."""
    y = np.asarray(targets) > 0.5
    m, n = int(y.sum()), int((~y).sum())
    if m < 2 or n < 2:
        raise ValueError("DeLong needs at least two positives and two negatives")
    aucs, v_pos, v_neg = [], [], []
    for s in scores:
        s = np.asarray(s, float)
        pos, neg = s[y], s[~y]
        joint = rankdata(np.r_[pos, neg])  # mid-ranks count ties as one half
        # P(score of a random negative < this positive), and the counterpart for negatives
        v10 = (joint[:m] - rankdata(pos)) / n
        v01 = 1.0 - (joint[m:] - rankdata(neg)) / m
        aucs.append(v10.mean())
        v_pos.append(v10)
        v_neg.append(v01)
    cov = np.atleast_2d(np.cov(v_pos)) / m + np.atleast_2d(np.cov(v_neg)) / n
    return np.array(aucs), cov


def auroc_ci(targets: np.ndarray, scores: np.ndarray, level: float = 0.95) -> Tuple[float, float, float]:
    """``(auroc, low, high)``; the interval is built on the logit scale, so it stays inside (0, 1).

    With perfect separation the estimated variance is zero and no interval can be derived: the
    bounds are then ``nan`` rather than a misleading zero-width interval.
    """
    auc, cov = delong_covariance(targets, scores)
    a, var = float(auc[0]), float(cov[0, 0])
    if not 0 < a < 1 or var <= 0:
        return a, float("nan"), float("nan")
    half = norm.ppf(0.5 + level / 2) * np.sqrt(var) / (a * (1 - a))
    centre = np.log(a / (1 - a))
    low, high = 1 / (1 + np.exp(-(centre - half))), 1 / (1 + np.exp(-(centre + half)))
    return a, float(low), float(high)


def _z_test(diff: float, var: float) -> float:
    if var <= 1e-18:
        return 1.0 if abs(diff) < 1e-12 else float("nan")
    return float(2 * norm.sf(abs(diff) / np.sqrt(var)))


def paired_auroc_test(targets: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray) -> Dict[str, float]:
    """Two-sided DeLong test for two models evaluated on the *same* images."""
    auc, cov = delong_covariance(targets, scores_a, scores_b)
    diff = float(auc[0] - auc[1])
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    return {"auroc_a": float(auc[0]), "auroc_b": float(auc[1]), "difference": diff, "p_value": _z_test(diff, var)}


def unpaired_auroc_test(y_a: np.ndarray, s_a: np.ndarray, y_b: np.ndarray, s_b: np.ndarray) -> Dict[str, float]:
    """Two-sided test for one model on two *disjoint* groups of images (e.g. two patient subgroups)."""
    (a,), va = delong_covariance(y_a, s_a)
    (b,), vb = delong_covariance(y_b, s_b)
    diff = float(a - b)
    return {"difference": diff, "p_value": _z_test(diff, float(va[0, 0] + vb[0, 0]))}


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (family-wise error control); ``nan`` entries are ignored."""
    p = np.asarray(p_values, float)
    out = np.full(p.shape, np.nan)
    idx = np.flatnonzero(~np.isnan(p))
    order = idx[np.argsort(p[idx], kind="stable")]
    k = len(order)
    out[order] = np.minimum(np.maximum.accumulate(p[order] * (k - np.arange(k))), 1.0)
    return out


def cluster_bootstrap(
    statistic: Callable[[np.ndarray], float],
    clusters: np.ndarray,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: Optional[int] = 0,
) -> Tuple[float, float]:
    """Percentile interval of ``statistic(indices)`` when whole clusters (patients) are resampled.

    Replicates for which the statistic is undefined (``nan``, e.g. no positives drawn) are dropped.
    """
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        draw = rng.integers(len(members), size=len(members))
        vals[b] = statistic(np.concatenate([members[c] for c in draw]))
    vals = vals[~np.isnan(vals)]
    if not len(vals):
        return float("nan"), float("nan")
    low, high = np.quantile(vals, [0.5 - level / 2, 0.5 + level / 2])
    return float(low), float(high)

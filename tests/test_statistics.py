import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from cxrtrust.data.datasets import patient_metadata
from cxrtrust.statistics import auroc_ci, cluster_bootstrap, delong_covariance, holm, paired_auroc_test
from cxrtrust.subgroups import age_bands, subgroup_audit, worst_gaps

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def test_delong_matches_the_pairwise_definition_with_ties():
    rng = np.random.default_rng(0)
    y = rng.random(80) < 0.4
    s = np.round(rng.normal(size=(2, 80)) + y, 1)  # rounding creates ties
    auc, cov = delong_covariance(y, *s)
    psi = [(x[y][:, None] > x[~y]) + 0.5 * (x[y][:, None] == x[~y]) for x in s]
    v10, v01 = [q.mean(1) for q in psi], [q.mean(0) for q in psi]
    np.testing.assert_allclose(auc, [roc_auc_score(y, x) for x in s])
    np.testing.assert_allclose(cov, np.cov(v10) / y.sum() + np.cov(v01) / (~y).sum())


def test_interval_coverage_and_type_one_error():
    rng = np.random.default_rng(1)
    true = 0.7602499  # Phi(1 / sqrt(2))
    covered, rejected, runs = 0, 0, 500
    for _ in range(runs):
        y = np.arange(200) < 60
        shared = rng.normal(size=200) + y
        a = shared + 0.5 * rng.normal(size=200)
        b = shared + 0.5 * rng.normal(size=200)  # equally good and correlated with a
        _, low, high = auroc_ci(y, rng.normal(size=200) + y)
        covered += low <= true <= high
        rejected += paired_auroc_test(y, a, b)["p_value"] < 0.05
    assert 0.92 < covered / runs < 0.98
    assert 0.02 < rejected / runs < 0.09


def test_degenerate_cases():
    y = np.array([0, 0, 0, 1, 1, 1])
    a, low, high = auroc_ci(y, np.arange(6))
    assert a == 1.0 and np.isnan(low) and np.isnan(high)
    assert paired_auroc_test(y, np.array([1, 4, 2, 3, 5, 6]), np.array([1, 4, 2, 3, 5, 6]))["p_value"] == 1.0
    with pytest.raises(ValueError):
        auroc_ci(np.array([0, 0, 0, 1]), np.arange(4))


def test_holm_adjustment():
    np.testing.assert_allclose(holm(np.array([0.01, np.nan, 0.04, 0.03])), [0.03, np.nan, 0.06, 0.06])


def test_cluster_bootstrap_is_wider_when_images_repeat_patients():
    x = np.repeat(np.random.default_rng(0).normal(size=40), 10)  # ten identical images per patient
    by_image = cluster_bootstrap(lambda i: x[i].mean(), np.arange(400))
    by_patient = cluster_bootstrap(lambda i: x[i].mean(), np.repeat(np.arange(40), 10))
    assert np.diff(by_patient)[0] > 2 * np.diff(by_image)[0]


def _cohort(n=3000, seed=0):
    """Finding A is under-detected in group F; finding B is unaffected."""
    rng = np.random.default_rng(seed)
    sex = rng.choice(["F", "M", ""], n, p=[0.45, 0.45, 0.1])
    y = (rng.random((n, 2)) < 0.3).astype(float)
    logits = 3 * y - 1.5 + rng.normal(size=(n, 2))
    logits[:, 0] -= 2.0 * ((sex == "F") & (y[:, 0] == 1))
    return logits, y, sex


def test_audit_finds_the_underdiagnosed_group():
    logits, y, sex = _cohort()
    rows = subgroup_audit(1 / (1 + np.exp(-logits)), y, sex, ["A", "B"], np.array([0.5, 0.5]))
    assert len(rows) == 4 and {r["group"] for r in rows} == {"F", "M"}  # missing sex is excluded
    by = {(r["finding"], r["group"]): r for r in rows}
    assert by["A", "F"]["fnr_gap"] > 0.3 and by["A", "F"]["auroc_gap"] < 0 and by["A", "F"]["p_adjusted"] < 1e-3
    assert abs(by["B", "F"]["fnr_gap"]) < 0.08
    assert worst_gaps(rows)[0] is by["A", "F"]


def test_small_groups_are_not_overinterpreted():
    logits, y, _ = _cohort(200)
    groups = np.array(["rare"] * 5 + ["common"] * 195)
    rows = subgroup_audit(logits, y, groups, ["A", "B"], np.zeros(2))
    assert all(np.isnan(r["auroc"]) and np.isnan(r["p_adjusted"]) for r in rows if r["group"] == "rare")


def test_metadata_is_normalised():
    nih = pd.DataFrame({"Patient Age": ["058Y", 7, None], "Patient Gender": ["M", "F", None]})
    nih["View Position"] = ["PA", "AP", None]
    m = patient_metadata(nih)
    assert m["sex"].tolist() == ["M", "F", ""] and m["view"].tolist() == ["PA", "AP", ""]
    assert age_bands(m["age"].to_numpy()).tolist() == ["40-59", "0-39", ""]
    chexpert = pd.DataFrame({"Sex": ["Female", "Unknown"], "Age": [85, 60], "AP/PA": ["AP", "PA"]})
    m = patient_metadata(chexpert)
    assert m["sex"].tolist() == ["F", ""] and age_bands(m["age"].to_numpy()).tolist() == ["80+", "60-79"]


def test_audit_and_compare_tools(tmp_path):
    logits, y, sex = _cohort(600)
    age = np.random.default_rng(0).integers(20, 95, 600).astype(float)
    common = dict(val_logits=logits, val_targets=y, targets=y, labels=np.array(["A", "B"]), meta_sex=sex, meta_age=age,
                  meta_patient_id=np.array([f"p{i // 3}" for i in range(600)]))  # fmt: skip
    noisy = logits + 2 * np.random.default_rng(1).normal(size=logits.shape)
    np.savez(tmp_path / "a.npz", logits=logits, **common)
    np.savez(tmp_path / "b.npz", logits=noisy, **common)

    def run(*args):
        return subprocess.run([sys.executable, *map(str, args)], check=True, capture_output=True, text=True).stdout

    by = ["--by", "sex", "age", "view"]
    out = run(TOOLS / "audit.py", "--logits", tmp_path / "a.npz", *by, "--out", tmp_path / "t.csv")
    assert "missed more often: A in F" in out and "no 'view' metadata" in out
    assert set(pd.read_csv(tmp_path / "t.csv")["attribute"]) == {"sex", "age"}
    out = run(TOOLS / "compare.py", "--a", tmp_path / "a.npz", "--b", tmp_path / "b.npz", "--n-boot", 100)
    assert "bootstrap over patients" in out

"""Unit tests for the label-free data-scaling learning-curve analysis (fit_learning_curve.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_FIT_PATH = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "workflows"
    / "training"
    / "experiments"
    / "labelfree-data-scaling"
    / "fit_learning_curve.py"
)


def _load_module():
    pytest.importorskip("pandas")
    spec = importlib.util.spec_from_file_location("fit_learning_curve", _FIT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_run(out_root: Path, name: str, *, ap: float, mitotic: float | None = None) -> None:
    """Write minimal seg-eval CSVs for one N<n>_r<r> run."""
    import pandas as pd

    d = out_root / "training" / name
    d.mkdir(parents=True)
    pd.DataFrame({"model": name, "condition": "c", "iou_threshold": [0.5, 0.7], "average_precision": [ap, 0.1]}).to_csv(
        d / "accuracy_vs_iou.csv", index=False
    )
    if mitotic is not None:
        pd.DataFrame(
            {
                "model": name,
                "condition": "c",
                "gt_class": ["mitotic", "mitotic"],
                "iou_threshold": [0.5, 0.7],
                "recall": [mitotic, 0.1],
                "n_objects": [10, 10],
            }
        ).to_csv(d / "recall_vs_iou_by_class.csv", index=False)


@pytest.mark.unit
def test_collect_points_parses_N_and_replicate(tmp_path):
    fit = _load_module()
    _write_run(tmp_path, "N1_r0", ap=0.40)
    _write_run(tmp_path, "N4_r0", ap=0.60)
    _write_run(tmp_path, "N4_r1", ap=0.64)
    pts = fit.collect_points(tmp_path, "ap")
    assert set(zip(pts["N"], pts["replicate"])) == {(1, 0), (4, 0), (4, 1)}
    assert pts[(pts["N"] == 4) & (pts["replicate"] == 1)]["value"].iloc[0] == pytest.approx(0.64)


@pytest.mark.unit
def test_per_n_summary_means_across_replicates(tmp_path):
    fit = _load_module()
    _write_run(tmp_path, "N4_r0", ap=0.60)
    _write_run(tmp_path, "N4_r1", ap=0.70)
    summary = fit.per_n_summary(fit.collect_points(tmp_path, "ap"))
    row = summary[summary["N"] == 4].iloc[0]
    assert row["mean"] == pytest.approx(0.65)
    assert row["n_replicates"] == 2


@pytest.mark.unit
def test_collect_points_mitotic_absent_is_nan(tmp_path):
    fit = _load_module()
    _write_run(tmp_path, "N4_r0", ap=0.60)  # no recall CSV
    pts = fit.collect_points(tmp_path, "mitotic")
    assert pts["value"].isna().all()
    # ... so the per-N summary drops it entirely rather than averaging NaNs.
    assert fit.per_n_summary(pts).empty


@pytest.mark.unit
def test_fit_power_law_recovers_saturating_shape(tmp_path):
    """A synthetic saturating curve fits with asymptote near the true ceiling and a plausible N*."""
    pytest.importorskip("scipy")
    fit = _load_module()
    # true curve: 0.8 - 0.5 * N^-0.6, sampled at several N
    A_true, B_true, alpha_true = 0.8, 0.5, 0.6
    for n in (1, 2, 4, 8, 16):
        _write_run(tmp_path, f"N{n}_r0", ap=A_true - B_true * n ** (-alpha_true))
    report = fit.analyze(tmp_path, "ap", target_frac=0.95)
    assert report["fit"] is not None
    assert report["fit"]["A"] == pytest.approx(A_true, abs=0.05)
    # N* to reach 95% of the asymptote is a positive, finite stack count.
    assert report["n_star"] == report["n_star"]  # not NaN
    assert report["n_star"] >= 1


@pytest.mark.unit
def test_analyze_skips_fit_with_too_few_N(tmp_path):
    """Fewer than 3 distinct N -> per-N means but no fit / N* (fail-soft, not a crash)."""
    fit = _load_module()
    _write_run(tmp_path, "N1_r0", ap=0.4)
    _write_run(tmp_path, "N2_r0", ap=0.6)
    report = fit.analyze(tmp_path, "ap", target_frac=0.95)
    assert report["fit"] is None
    assert not report["summary"].empty
    assert report["n_star"] != report["n_star"]  # NaN


@pytest.mark.unit
def test_class_recall_reads_mitotic_row(tmp_path):
    """class_recall_at_0_5 reads the phenotype row; NaN when the CSV is absent."""
    fit = _load_module()
    _write_run(tmp_path, "N4_r0", ap=0.6, mitotic=0.33)
    assert fit.class_recall_at_0_5(tmp_path / "training" / "N4_r0", "mitotic") == pytest.approx(0.33)
    _write_run(tmp_path, "N4_r1", ap=0.6)  # no recall CSV
    v = fit.class_recall_at_0_5(tmp_path / "training" / "N4_r1", "mitotic")
    assert v != v  # NaN


@pytest.mark.unit
def test_stacks_to_plateau_rejects_invalid_target_and_zero_B(tmp_path):
    """target_frac outside (0,1) -> NaN; B<=0 (already flat) -> smallest observed N, not 0."""
    import pandas as pd

    fit = _load_module()
    summary = pd.DataFrame({"N": [2, 4, 8], "mean": [0.7, 0.7, 0.7], "std": [0, 0, 0], "n_replicates": [1, 1, 1]})
    good_fit = {"A": 0.7, "B": 0.3, "alpha": 0.6}
    assert fit.stacks_to_plateau(good_fit, summary, 1.5) != fit.stacks_to_plateau(good_fit, summary, 1.5)  # NaN
    flat_fit = {"A": 0.7, "B": 0.0, "alpha": 0.6}
    assert fit.stacks_to_plateau(flat_fit, summary, 0.95) == 2.0  # smallest observed N, never 0


@pytest.mark.unit
def test_fit_power_law_handles_perfect_score(tmp_path):
    """A max value of 1.0 must not collapse the A bounds (curve_fit rejects equal lo/hi)."""
    pytest.importorskip("scipy")
    fit = _load_module()
    for n, y in ((1, 0.9), (2, 0.95), (4, 0.99), (8, 1.0), (16, 1.0)):
        _write_run(tmp_path, f"N{n}_r0", ap=y)
    report = fit.analyze(tmp_path, "ap", target_frac=0.95)
    assert report["fit"] is not None  # did not crash on the perfect-score boundary
    assert report["n_star"] >= 1


@pytest.mark.unit
def test_main_prints_and_returns_zero(tmp_path, capsys):
    """main() runs end-to-end over a small tree and reports per-metric sections."""
    fit = _load_module()
    for n in (1, 2, 4, 8):
        _write_run(tmp_path, f"N{n}_r0", ap=0.4 + 0.05 * n, mitotic=0.1 + 0.02 * n)
    rc = fit.main(["fit_learning_curve.py", str(tmp_path), "0.9", "--metric=ap,mitotic"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "learning curve: ap" in out and "learning curve: mitotic" in out


@pytest.mark.unit
def test_main_no_args_prints_usage(capsys):
    fit = _load_module()
    assert fit.main(["fit_learning_curve.py"]) == 2
    assert "learning curve" in capsys.readouterr().out.lower()  # the module docstring/usage


@pytest.mark.unit
def test_main_rejects_invalid_target_frac(tmp_path, capsys):
    """target_frac outside (0,1) is rejected at CLI parse before any fitting."""
    fit = _load_module()
    rc = fit.main(["fit_learning_curve.py", str(tmp_path), "1.5"])
    assert rc == 2
    assert "target_frac must be in (0, 1)" in capsys.readouterr().err

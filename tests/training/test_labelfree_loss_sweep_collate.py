"""Unit tests for the label-free loss-sweep AP collator (docs experiment helper)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_COLLATE_PATH = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "workflows"
    / "training"
    / "experiments"
    / "labelfree-loss-sweep"
    / "collate_ap.py"
)


def _load_collate():
    """Import the standalone collate_ap.py script by path (it is not a package module)."""
    pytest.importorskip("pandas")
    spec = importlib.util.spec_from_file_location("collate_ap", _COLLATE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def _write_run(
    out_root: Path,
    model_name: str,
    *,
    ap_at_half: float,
    depth_ys: list[float],
    mitotic_recall_at_half: float | None = None,
) -> None:
    """Write minimal seg-eval CSVs for one run under <out>/training/<model_name>/."""
    import pandas as pd

    d = out_root / "training" / model_name
    d.mkdir(parents=True)
    pd.DataFrame(
        {
            "model": model_name,
            "condition": "c",
            "iou_threshold": [0.3, 0.5, 0.7],
            "average_precision": [0.9, ap_at_half, 0.1],
        }
    ).to_csv(d / "accuracy_vs_iou.csv", index=False)
    if mitotic_recall_at_half is not None:
        pd.DataFrame(
            {
                "model": model_name,
                "condition": "c",
                "gt_class": ["mitotic", "mitotic"],
                "iou_threshold": [0.5, 0.7],
                "recall": [mitotic_recall_at_half, 0.1],
                "n_objects": [12, 12],
            }
        ).to_csv(d / "recall_vs_iou_by_class.csv", index=False)
    pd.DataFrame(
        {
            "row": ["accuracy_vs_z_centroid_um"] * len(depth_ys),
            "condition": "c",
            "model": model_name,
            "x": list(range(len(depth_ys))),
            "y": depth_ys,
        }
    ).to_csv(d / "accuracy_vs_depth_and_cnr.csv", index=False)


@pytest.mark.unit
def test_ap_at_0_5_reads_threshold_row(tmp_path):
    """ap_at_0_5 returns the average_precision at iou_threshold==0.5."""
    collate = _load_collate()
    _write_run(tmp_path, "m", ap_at_half=0.55, depth_ys=[0.8, 0.6])
    assert collate.ap_at_0_5(tmp_path / "training" / "m") == pytest.approx(0.55)


@pytest.mark.unit
def test_ap_at_0_5_missing_is_nan(tmp_path):
    """A run with no accuracy_vs_iou.csv yields NaN (skipped, not a crash)."""
    collate = _load_collate()
    ap = collate.ap_at_0_5(tmp_path / "training" / "absent")
    assert ap != ap  # NaN


@pytest.mark.unit
def test_rank_arms_raises_when_no_valid_ap(tmp_path):
    """With no arm having a 0.5 AP row, rank_arms fails closed instead of picking a NaN winner."""
    collate = _load_collate()
    (tmp_path / "training" / "m1").mkdir(parents=True)  # run dir exists but no seg-eval CSVs
    with pytest.raises(ValueError, match="No arm has a valid AP@0.5"):
        collate.rank_arms(tmp_path, [("m1", "m1")])


@pytest.mark.unit
def test_rank_arms_orders_by_ap_then_depth(tmp_path):
    """rank_arms sorts by AP@0.5 desc, tiebreaking on mean depth accuracy."""
    collate = _load_collate()
    _write_run(tmp_path, "low", ap_at_half=0.40, depth_ys=[0.9, 0.9])
    _write_run(tmp_path, "hi_a", ap_at_half=0.60, depth_ys=[0.5, 0.5])  # tie on AP...
    _write_run(tmp_path, "hi_b", ap_at_half=0.60, depth_ys=[0.8, 0.8])  # ...higher depth wins

    ranked = collate.rank_arms(tmp_path, [("low", "low"), ("hi_a", "hi_a"), ("hi_b", "hi_b")])
    assert list(ranked["arm"]) == ["hi_b", "hi_a", "low"]


@pytest.mark.unit
def test_mitotic_recall_reads_class_subset_row(tmp_path):
    """mitotic_recall_at_0_5 reads the mitotic gt_class row at iou 0.5; NaN when the CSV is absent."""
    collate = _load_collate()
    _write_run(tmp_path, "m", ap_at_half=0.6, depth_ys=[0.8], mitotic_recall_at_half=0.42)
    _write_run(tmp_path, "no_clf", ap_at_half=0.6, depth_ys=[0.8])  # no recall CSV
    assert collate.mitotic_recall_at_0_5(tmp_path / "training" / "m") == pytest.approx(0.42)
    assert collate.mitotic_recall_at_0_5(tmp_path / "training" / "no_clf") != collate.mitotic_recall_at_0_5(
        tmp_path / "training" / "no_clf"
    )  # NaN


@pytest.mark.unit
def test_rank_arms_by_mitotic_recall_overrides_ap_order(tmp_path):
    """rank_by='mitotic_recall@0.5' ranks on the phenotype subset, not global AP."""
    collate = _load_collate()
    # arm A wins on global AP but is WORSE at mitotics; arm B is the mitotic winner.
    _write_run(tmp_path, "A", ap_at_half=0.80, depth_ys=[0.9], mitotic_recall_at_half=0.20)
    _write_run(tmp_path, "B", ap_at_half=0.60, depth_ys=[0.9], mitotic_recall_at_half=0.55)

    by_ap = collate.rank_arms(tmp_path, [("A", "A"), ("B", "B")], rank_by="AP@0.5")
    assert list(by_ap["arm"]) == ["A", "B"]

    by_mito = collate.rank_arms(tmp_path, [("A", "A"), ("B", "B")], rank_by="mitotic_recall@0.5")
    assert list(by_mito["arm"]) == ["B", "A"]


@pytest.mark.unit
def test_rank_arms_raises_on_unknown_rank_by(tmp_path):
    collate = _load_collate()
    _write_run(tmp_path, "m", ap_at_half=0.6, depth_ys=[0.8], mitotic_recall_at_half=0.4)
    with pytest.raises(ValueError, match="rank_by must be"):
        collate.rank_arms(tmp_path, [("m", "m")], rank_by="bogus")

"""Unit tests for learning-curve sweep helpers (no cellpose/GPU)."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

from bfs2.training.sweep import (
    DeviceLease,
    _safe_model_name,
    best_base_model,
    compute_sweep_sizes,
    plot_learning_curves,
    plot_model_loss_curves,
    summarize_model_comparison,
    summarize_sweep,
    write_sweep_results_csv,
)


@pytest.mark.unit
def test_compute_sweep_sizes_fractions_and_counts():
    """Test that fractions and absolute counts both resolve to clamped counts."""
    assert compute_sweep_sizes(100, [0.1, 0.5, 1.0]) == [10, 50, 100]
    assert compute_sweep_sizes(100, [50, 200]) == [50, 100]  # 200 clamped to total


@pytest.mark.unit
def test_compute_sweep_sizes_dedup_and_sort():
    """Test that duplicate/zero sizes are removed and results sorted."""
    assert compute_sweep_sizes(100, [0.5, 50, 0.0, 1.0, 1.0]) == [50, 100]


@pytest.mark.unit
def test_compute_sweep_sizes_empty_total():
    """Test that a zero pool yields no sizes."""
    assert compute_sweep_sizes(0, [0.5]) == []


@pytest.mark.unit
def test_device_lease_never_hands_out_a_busy_device():
    """Test that two concurrent runs cannot land on the same GPU.

    The static ``devices[i % len(devices)]`` map this replaces was fixed before
    anything started, so it only held one-run-per-GPU while every run took the
    same time. In a real 4-model comparison ``cpdino`` (20 h) and ``cpsam`` both
    drew index 1, overlapped on one card, and both died of CUDA OOM at the ~15 h
    mark while the other GPU sat idle.

    Runs here finish in a deliberately uneven order, which is exactly the case
    the old mapping got wrong.
    """
    leases = DeviceLease([0, 1])
    # More workers than devices, all released together: without real contention
    # (workers == devices) nothing ever waits for a lease, and even a naive
    # allocator that reuses a busy device would pass.
    start = threading.Barrier(8, timeout=10)
    lock = threading.Lock()
    held: dict[int, int] = {0: 0, 1: 0}
    collisions = []
    seen_devices = set()

    def _run(i: int) -> None:
        start.wait()
        with leases.lease() as device:
            with lock:
                held[device] += 1
                seen_devices.add(device)
                if held[device] > 1:
                    collisions.append(device)
            time.sleep(0.02 * (1 + i % 3))  # uneven durations
            with lock:
                held[device] -= 1

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_run, range(8)))

    assert not collisions, f"two runs held device(s) {sorted(set(collisions))} at once"
    assert seen_devices == {0, 1}, f"a device was never used: {seen_devices}"


@pytest.mark.unit
def test_device_lease_with_no_devices_yields_zero():
    """Test that an empty device list still runs, unbounded, on device 0.

    CPU-only and single-implicit-device setups must not block on an empty pool.
    """
    leases = DeviceLease([])
    with leases.lease() as first, leases.lease() as second:
        assert first == 0 and second == 0


@pytest.mark.unit
def test_device_lease_returns_the_device_after_a_failure():
    """Test that a raising run does not leak its device.

    One base model failing is expected (the comparison catches and records it);
    if the lease were not released the pool would starve and the remaining
    models would hang forever instead of running.
    """
    leases = DeviceLease([3])
    with pytest.raises(RuntimeError):
        with leases.lease() as device:
            assert device == 3
            raise RuntimeError("boom")
    with leases.lease() as device:
        assert device == 3


@pytest.mark.unit
def test_summarize_sweep_empty():
    """Test that no records yield an empty frame with the key columns."""
    df = summarize_sweep([])
    assert df.empty
    assert "n_train_images" in df.columns


@pytest.mark.unit
def test_write_sweep_results_csv(tmp_path):
    """Test that the sweep results CSV is written."""
    df = summarize_sweep([{"n_train_images": 10, "n_train_objects": 90, "ap_slice": 0.6}])
    path = write_sweep_results_csv(df, tmp_path / "sweep_results.csv")
    assert pd.read_csv(path).iloc[0]["n_train_images"] == 10


@pytest.mark.unit
def test_plot_learning_curves_handles_missing_metric(tmp_path):
    """Test that a missing metric column produces no plots (no crash)."""
    df = summarize_sweep([{"n_train_images": 10, "n_train_objects": 90}])
    assert plot_learning_curves(df, tmp_path, "ap_volume") == []


# --- model comparison (--base-models) ---------------------------------------


@pytest.mark.unit
def test_safe_model_name_sanitizes_path_and_chars():
    """Test that names are reduced to a path stem with only safe characters."""
    assert _safe_model_name("cpsam_v2") == "cpsam_v2"
    assert _safe_model_name("cpdino-vitb") == "cpdino-vitb"
    assert _safe_model_name("/models/my custom.pt") == "my_custom.pt"


@pytest.mark.unit
def test_summarize_model_comparison_sorts_by_ap_desc():
    """Test that models are ordered best-AP first."""
    df = summarize_model_comparison(
        [
            {"base_model": "a", "ap_slice": 0.5},
            {"base_model": "b", "ap_slice": 0.9},
        ]
    )
    assert list(df["base_model"]) == ["b", "a"]


@pytest.mark.unit
def test_summarize_model_comparison_prefers_volume_metric():
    """Test that ranking uses ap_volume when present, not ap_slice."""
    df = summarize_model_comparison(
        [
            {"base_model": "a", "ap_slice": 0.9, "ap_volume": 0.4},
            {"base_model": "b", "ap_slice": 0.1, "ap_volume": 0.8},
        ]
    )
    assert list(df["base_model"]) == ["b", "a"]


@pytest.mark.unit
def test_summarize_model_comparison_empty():
    """Test that no records yield an empty frame with the key column."""
    df = summarize_model_comparison([])
    assert df.empty
    assert "base_model" in df.columns


@pytest.mark.unit
def test_best_base_model_returns_top_row():
    """Test that the winning (model, metric, value) tuple is returned."""
    df = summarize_model_comparison(
        [
            {"base_model": "a", "ap_volume": 0.4},
            {"base_model": "b", "ap_volume": 0.8},
        ]
    )
    assert best_base_model(df) == ("b", "ap_volume", 0.8)


@pytest.mark.unit
def test_best_base_model_none_without_metric():
    """Test that a frame with no AP metric yields None."""
    df = summarize_model_comparison([{"base_model": "a", "n_train_images": 5}])
    assert best_base_model(df) is None


@pytest.mark.unit
def test_plot_model_loss_curves_empty_returns_none(tmp_path):
    """Test that no usable curves produce no plot (no crash)."""
    assert plot_model_loss_curves([], tmp_path) is None
    assert plot_model_loss_curves([("a", [], [])], tmp_path) is None


@pytest.mark.unit
def test_plot_model_loss_curves_writes_png(tmp_path):
    """Test that overlaid per-model loss curves are saved to a PNG."""
    pytest.importorskip("matplotlib")
    path = plot_model_loss_curves([("a", [0.5, 0.3], [0.6, 0.4]), ("b", [0.4, 0.2], [])], tmp_path)
    assert path is not None
    assert path.exists()


@pytest.mark.unit
def test_run_model_comparison_wires_per_model(tmp_path, monkeypatch):
    """Test that each base model is fine-tuned on the shared staging and ranked."""
    import numpy as np
    import tifffile

    from bfs2.training import trainer as trainer_mod
    from bfs2.training.sweep import run_model_comparison
    from bfs2.training.trainer import StagingInfo, TrainOutcome

    train_dir = tmp_path / "stage" / "train"
    train_dir.mkdir(parents=True)
    mask = np.zeros((8, 8), dtype=np.uint16)
    mask[0:2, 0:2] = 1
    mask[4:6, 4:6] = 2
    tifffile.imwrite(str(train_dir / "s0_masks.tif"), mask)

    staging = StagingInfo(
        train_dir=train_dir,
        test_dir=train_dir,
        n_source_volumes=1,
        n_train_volumes=1,
        n_test_volumes=0,
        n_train_slices=7,
        n_test_slices=0,
    )
    monkeypatch.setattr(trainer_mod, "prepare_staging", lambda request, out: staging)

    calls = []

    def fake_finetune(request, stg, out):
        calls.append((request.base_model, request.gpu_device, request.model_name))
        ap = 0.9 if request.base_model == "cpsam_v2" else 0.5
        return TrainOutcome(
            model_path=out / "m",
            train_losses=[0.5, 0.3],
            # Trailing 0.0 mimics a non-eval final epoch; final_test_loss must be 0.4.
            test_losses=[0.6, 0.4, 0.0],
            eval_metrics={"slice": {"0.5": ap, "0.75": ap - 0.1}},
        )

    monkeypatch.setattr(trainer_mod, "finetune", fake_finetune)

    from bfs2.types import TrainingRequest

    req = TrainingRequest(dataset_dirs=[tmp_path], output_dir=tmp_path / "req_out", model_name="bfs")
    out_root = tmp_path / "out"
    df = run_model_comparison(req, ["cpsam", "cpsam_v2"], out_root, gpu_devices=[0])

    assert len(calls) == 2
    assert {c[2] for c in calls} == {"bfs_cpsam", "bfs_cpsam_v2"}
    # Best-AP model (cpsam_v2) sorts first.
    assert list(df["base_model"]) == ["cpsam_v2", "cpsam"]
    # Objects counted once from the shared staging (max label == 2).
    assert set(df["n_train_objects"]) == {2}
    assert (out_root / "model_sweep_results.csv").exists()
    # final_test_loss = last NON-ZERO test loss (0.4), not the trailing 0.0 slot.
    assert set(df["final_test_loss"].dropna()) == {0.4}
    # Per-threshold AP columns are recorded in addition to the ranking column ap_slice.
    assert "ap_slice_0.5" in df.columns and "ap_slice_0.75" in df.columns
    # Every model dir gets a reproducible training recipe.
    for safe in ("cpsam", "cpsam_v2"):
        cmd = out_root / f"model_{safe}" / "training_command.txt"
        assert cmd.exists() and "bfs train" in cmd.read_text()


@pytest.mark.unit
def test_device_lease_rejects_duplicate_device_ids():
    """Test that a repeated GPU id is refused rather than silently oversubscribed.

    Two pool entries for one card let two workers hold it at once — the very
    collision this class exists to prevent. Reachable in practice:
    ``parse_gpu_devices("0,0")`` returns ``[0, 0]``.
    """
    with pytest.raises(ValueError, match="each GPU id must occur once"):
        DeviceLease([0, 1, 0])

"""Label-free TensorRT build policy, shared logger and brightfield-channel check.

None of this needs torch, so it runs in CI (which installs none); the lazy-build tests
that drive ``compile_lf_model_trt`` and ``LabelFreePredictor`` are in
``test_lf_trt_lazy_build.py``.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from bfs2.utils import trt_build_policy as policy

# --- workspace sizing ------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("free_mb", "expected"),
    [
        (None, policy.MAX_WORKSPACE_MB),
        (100, policy.MIN_WORKSPACE_MB),
        (6500, 4550),
        (100_000, policy.MAX_WORKSPACE_MB),
    ],
)
def test_workspace_is_seventy_percent_of_free_vram_within_bounds(free_mb, expected):
    assert policy.pick_workspace_mb(free_mb) == expected


# --- failed-build marker ---------------------------------------------------------------


@pytest.mark.unit
def test_failed_build_is_skipped_until_more_vram_is_free(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("BFS2_TRT_RETRY", raising=False)
    plan = tmp_path / "lf_x.plan"
    assert not policy.should_skip_failed_build(plan, 3000)  # no marker yet

    policy.record_failed_build(plan, 3000, 1500, RuntimeError("oom"))

    assert policy.should_skip_failed_build(plan, 3000)
    assert policy.should_skip_failed_build(plan, 3500)  # under the 1.25x retry factor
    assert not policy.should_skip_failed_build(plan, 4000)


@pytest.mark.unit
def test_the_marker_records_what_the_failed_build_had(tmp_path: Path):
    plan = tmp_path / "engines" / "lf_x.plan"  # parent does not exist yet
    policy.record_failed_build(plan, 3000, 1500, RuntimeError("Requested size was 1024 bytes"))

    marker = json.loads(policy.failed_marker_path(plan).read_text(encoding="utf-8"))
    assert marker["free_mb"] == 3000 and marker["workspace_mb"] == 1500
    assert marker["error"] == "Requested size was 1024 bytes"
    assert policy.failed_marker_path(plan) == tmp_path / "engines" / "lf_x.failed.json"


@pytest.mark.unit
def test_retry_env_var_overrides_the_failure_marker(tmp_path: Path, monkeypatch):
    plan = tmp_path / "lf_x.plan"
    policy.record_failed_build(plan, 3000, 1500, RuntimeError("oom"))
    monkeypatch.setenv("BFS2_TRT_RETRY", "1")
    assert not policy.should_skip_failed_build(plan, 3000)


@pytest.mark.unit
@pytest.mark.parametrize(
    "content", ["{not json", "[1, 2]", "{}", '{"free_mb": null}', '{"free_mb": "lots"}', '{"free_mb": [3000]}']
)
def test_unusable_marker_does_not_block_a_build(tmp_path: Path, monkeypatch, content):
    monkeypatch.delenv("BFS2_TRT_RETRY", raising=False)
    plan = tmp_path / "lf_x.plan"
    policy.failed_marker_path(plan).write_text(content, encoding="utf-8")
    assert not policy.should_skip_failed_build(plan, 3000)


@pytest.mark.unit
def test_unknown_free_vram_does_not_block_a_build(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("BFS2_TRT_RETRY", raising=False)
    plan = tmp_path / "lf_x.plan"
    policy.record_failed_build(plan, 3000, 1500, RuntimeError("oom"))
    assert not policy.should_skip_failed_build(plan, None)


@pytest.mark.unit
def test_an_unwritable_marker_is_not_an_error(tmp_path: Path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("", encoding="utf-8")
    policy.record_failed_build(blocker / "lf_x.plan", 3000, 1500, RuntimeError("oom"))  # must not raise
    assert not (blocker / "lf_x.failed.json").exists()


# --- shared TensorRT logger ------------------------------------------------------------


@pytest.mark.unit
def test_trt_logger_is_created_once(monkeypatch):
    from bfs2.utils import trt_logger

    created: list[object] = []
    fake_trt = types.ModuleType("tensorrt")

    class _Logger:
        WARNING = 1

        def __init__(self, _severity):
            created.append(self)

    fake_trt.Logger = _Logger  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    monkeypatch.setattr(trt_logger, "_logger", None)

    assert trt_logger.get_trt_logger() is trt_logger.get_trt_logger()
    assert len(created) == 1


# --- brightfield channel is validated before the models load ---------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    "params", [None, {}, {"bf_channel_index": None}, {"bf_channel_index": ""}, {"bf_channel_index": " "}]
)
def test_unset_brightfield_channel_is_rejected(params):
    from bfs2.preprocessing.orchestrator import _require_lf_bf_channel

    with pytest.raises(ValueError, match="not set"):
        _require_lf_bf_channel(params)


@pytest.mark.unit
@pytest.mark.parametrize("raw", [-1, "-2"])
def test_negative_brightfield_channel_is_rejected(raw):
    from bfs2.preprocessing.orchestrator import _require_lf_bf_channel

    with pytest.raises(ValueError, match="0 or greater"):
        _require_lf_bf_channel({"bf_channel_index": raw})


@pytest.mark.unit
@pytest.mark.parametrize(("raw", "expected"), [(0, 0), ("2", 2), (" 1 ", 1)])
def test_set_brightfield_channel_is_returned_as_an_int(raw, expected):
    from bfs2.preprocessing.orchestrator import _require_lf_bf_channel

    assert _require_lf_bf_channel({"bf_channel_index": raw}) == expected


@pytest.mark.unit
def test_a_numeric_string_in_the_marker_still_counts(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("BFS2_TRT_RETRY", raising=False)
    plan = tmp_path / "lf_x.plan"
    policy.failed_marker_path(plan).write_text('{"free_mb": "3000"}', encoding="utf-8")
    assert policy.should_skip_failed_build(plan, 3000)
    assert not policy.should_skip_failed_build(plan, 4000)


@pytest.mark.unit
@pytest.mark.parametrize(("free_mb", "warns"), [(2500, True), (3999, True), (4000, False), (None, False)])
def test_low_free_vram_is_warned_before_a_build(caplog, free_mb, warns):
    with caplog.at_level("WARNING", logger=policy.logger.name):
        policy.warn_if_low_vram(free_mb)
    assert ("BFS2_TRT_RETRY=1" in caplog.text) is warns


# --- GPU batches fitted to free VRAM ---------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("requested", "per_item_mb", "free_mb", "expected"),
    [
        (4, 1456, 50_000, 4),  # plenty of memory: unchanged
        (4, 1456, 5_000, 2),  # 80% of 5000 MB holds two 1456 MB items
        (4, 1456, 1_000, 1),  # never below 1
        (4, None, 5_000, 4),  # no measurement: unchanged
        (4, 1456, None, 4),
        (4, 0.0, 5_000, 4),
        (0, 1456, 50_000, 1),
    ],
)
def test_a_batch_is_fitted_to_free_vram(requested, per_item_mb, free_mb, expected):
    assert policy.fit_batch_to_free_vram(requested, per_item_mb, free_mb) == expected


# --- Cellpose network batch fitted to the device ------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("requested", "per_tile_mb", "fixed_mb", "usable_mb", "expected"),
    [
        (32, 187, 2_400, 45_000, 32),  # cpsam on a 48 GB card: unchanged
        (32, 187, 2_400, 7_500, 16),  # cpsam on an 8 GB card: 21 tiles fit, rounded down to 16
        (24, 187, 2_400, 45_000, 24),  # a batch that fits is kept as given, power of two or not
        (32, 187, 2_400, 2_000, 1),  # the floor alone does not fit: batch 1, never 0
        (32, None, 2_400, 7_500, 32),  # no measurement: unchanged
        (32, 187, 2_400, None, 32),
        (0, 187, 2_400, 45_000, 1),
    ],
)
def test_the_cellpose_batch_is_fitted_to_the_device(requested, per_tile_mb, fixed_mb, usable_mb, expected):
    assert policy.fit_seg_batch_size(requested, per_tile_mb, fixed_mb, usable_mb) == expected


@pytest.mark.unit
def test_a_fitted_model_caps_the_eval_batch():
    class Model:
        pass

    model = Model()
    assert policy.fitted_batch_size(model, 32) == 32  # never fitted (CPU, or a caller's own model)
    setattr(model, policy.SEG_BATCH_ATTR, 8)
    assert policy.fitted_batch_size(model, 32) == 8
    assert policy.fitted_batch_size(model, 4) == 4  # a smaller request is honoured

"""Performance knobs must be reachable from a params CSV, and drift-free.

A perf key only takes effect headless if it is registered: `save_params_csv_simple`
writes only registered rows, so an unregistered key a widget sets is dropped on save
and the run silently falls back to a hardcoded default.

Also guards the widget-vs-registry default drift that made a fresh project run fp32
segmentation headless while the GUI's own help text documented bfloat16 as the default.
"""

from __future__ import annotations

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS

_BY_NAME = {p["Parameter"]: p for p in DEFAULT_PARAMS}

#: Perf keys consumed by params_adapter / the stage runners that a CSV must be able to
#: carry. Grouped by the surface that reads them.
_REQUIRED_PERF_KEYS = (
    # preprocessing (read straight off the params blob by the orchestrator)
    "io_workers",
    "cpu_workers",
    "gpu_workers",
    "parallel_scenes",
    "gpu_devices",
    "gpu_slots_per_device",
    "gpu_auto_tune",
    # segmentation
    "seg_gpu_devices",
    "seg_gpu_slots_per_device",
    "seg_gpu_auto_tune",
    "seg_batch_workers",
    "seg_batch_size",
    # features
    "feat_gpu_slots",
    "feat_io_workers",
    "feat_compute_workers",
    "feat_prefetch",
    "feat_chunk_size",
    "feat_memory_limit",
    # tracking
    "track_gpu_devices",
    "track_gpu_slots_per_device",
    "track_workers",
    # postprocess
    "post_workers",
    "post_threads",
    "post_copy_workers",
    "post_prefetch_readers",
    "post_gpu_batch_size",
)

#: Registered but read by nobody in either the GUI or headless path.
_REMOVED_ORPHANS = ("seg_workers", "track_io_workers", "track_async_io")


@pytest.mark.unit
@pytest.mark.parametrize("key", _REQUIRED_PERF_KEYS)
def test_perf_key_is_registered_with_a_usable_default(key):
    assert key in _BY_NAME, f"{key} is read by the pipeline but no CSV can carry it"
    assert str(_BY_NAME[key]["Value"]).strip(), f"{key} has an empty default"


@pytest.mark.unit
@pytest.mark.parametrize("key", _REMOVED_ORPHANS)
def test_orphan_perf_key_stays_unregistered(key):
    assert key not in _BY_NAME


@pytest.mark.unit
def test_bfloat16_default_is_off_so_pytorch_matches_tensorrt():
    """A bf16 PyTorch run segmented 100 nuclei where fp32 and the TensorRT engine find 113
    (raw low-irradiance H2B stack, cpdino-vitb), so the PyTorch default is fp32 like every
    engine. The registry, the schema and the Segment page must agree on it."""
    from pathlib import Path

    from bfs2.config.parameter_schema import SegmentationParameters

    assert _BY_NAME["seg_use_bfloat16"]["Value"] == "False"
    assert SegmentationParameters().seg_use_bfloat16 is False
    page = Path(__file__).resolve().parents[2] / "bfs2/ui/streamlit_app/pages/segment.py"
    widget = page.read_text(encoding="utf-8").split('"seg_use_bfloat16",', 1)[1].split(")", 1)[0]
    assert "default=False" in widget


@pytest.mark.unit
def test_prefetch_readers_default_matches_the_widget():
    assert _BY_NAME["post_prefetch_readers"]["Value"] == "4"


@pytest.mark.unit
def test_no_legacy_pp_prefixed_keys_remain():
    """post_* is the live prefix; pp_* is read by nothing."""
    assert [k for k in _BY_NAME if k.startswith("pp_")] == []


@pytest.mark.unit
def test_packaged_seed_csv_carries_no_legacy_pp_keys():
    import csv
    from pathlib import Path

    csv_path = Path(__file__).resolve().parents[2] / "bfs2/config/processing_parameters.csv"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        params = [row["Parameter"] for row in csv.DictReader(handle)]
    assert [p for p in params if p.startswith("pp_")] == []


@pytest.mark.unit
def test_direct_cli_seed_includes_every_registered_key():
    """The direct-CLI params seed used to come only from the packaged CSV, a stale
    subset that carried none of the post_* keys the postprocess stage requires."""
    from bfs2.cli_parity import _default_params

    seeded = set(_default_params())
    missing = sorted(set(_BY_NAME) - seeded)
    assert missing == [], f"registered keys missing from the direct-CLI seed: {missing}"


@pytest.mark.unit
def test_direct_cli_seed_keeps_installer_patched_cp3_paths():
    """The installer rewrites cp3_python / cp3_env_path in the packaged CSV, so its
    values must win over the registry defaults."""
    import csv
    from pathlib import Path

    from bfs2.cli_parity import _default_params

    csv_path = Path(__file__).resolve().parents[2] / "bfs2/config/processing_parameters.csv"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        packaged = {row["Parameter"]: row["Value"] for row in csv.DictReader(handle)}

    seeded = _default_params()
    for key in ("cp3_python", "cp3_env_path"):
        if key in packaged:
            assert seeded[key] == packaged[key]

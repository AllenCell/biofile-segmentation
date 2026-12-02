"""Tests for the per-POSITION (per-scene) denoise-contrast recast in
``bfs2.preprocessing.denoise_contrast``.

The "position" scope of optimize-contrast computes each position's recast from THAT scene's own
``float_stats_ch{ch}.json`` (no cross-scene median), writes it as PER-ROW filelist columns under
the SAME key names (``const_ch{ch}_out_min`` / ``out_max`` / ``raw_max``), and CLEARS the
``const_ch{ch}_*`` keys in ``configs/processing_parameters.csv`` so a value lives in exactly one
place. These tests pin: per-scene edits differ per row, land in the right rows under the same key
names, plate mode still medians, and the params-CSV const_ch keys get removed in position mode.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from bfs2.config.params_io import load_params_csv, save_params_csv
from bfs2.preprocessing import denoise_contrast as dc

pytestmark = pytest.mark.unit


def _write_scene_sidecar(
    project_dir: Path,
    scene_name: str,
    ch: int,
    *,
    p99: float,
    mode: float,
    in999: float,
    msp99: float | None = None,
    histogram: dict | None = None,
) -> Path:
    """Write ONE scene's denoise ``float_stats_ch{ch}.json`` sidecar and return the scene dir."""
    scene = project_dir / "preprocessed" / dc.STEP_FOLDERS["denoise"] / scene_name
    scene.mkdir(parents=True, exist_ok=True)
    d: dict = {"p99": p99, "mode": mode, "input_stats": {"p99.9": in999}}
    if msp99 is not None:
        d["input_stats"]["median_slice_p99"] = msp99
    if histogram is not None:
        d["histogram"] = histogram
    (scene / f"float_stats_ch{ch}.json").write_text(json.dumps({str(ch): d}))
    return scene


def _make_filelist(csv_path: Path, path: str, n_scenes: int) -> None:
    """Write a minimal filelist with one row per scene of ``path`` (scene_index 0..n-1)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"path": path, "scene_index": s, "valid": True, "selected": True, "scenes": f"S{s}"} for s in range(n_scenes)
    ]
    pd.DataFrame(rows).to_csv(csv_path, index=False)


def _make_params_csv(csv_path: Path) -> None:
    """Write a params CSV pre-seeded with a plate-wide const_ch3 recast + denoise_method."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"Parameter": "const_ch3_raw_max", "Value": "2000", "Stage": "denoise", "Description": ""},
        {"Parameter": "const_ch3_out_min", "Value": "0.01", "Stage": "denoise", "Description": ""},
        {"Parameter": "const_ch3_out_max", "Value": "0.5", "Stage": "denoise", "Description": ""},
        {"Parameter": "denoise_method", "Value": "Dynamic Rescaling", "Stage": "denoise", "Description": ""},
    ]
    save_params_csv(csv_path, rows, backup=False)


# ---------------------------------------------------------------------------
# Per-scene recast
# ---------------------------------------------------------------------------


def test_per_scene_edits_differ_between_scenes(tmp_path):
    """Each scene's recast comes from its OWN sidecar (no median), so different inputs -> different
    edits under the same const_ch key names."""
    proj = tmp_path / "3500008771"
    s0 = _write_scene_sidecar(proj, "expA_S0", 3, p99=0.4, mode=0.02, in999=600.0, msp99=500.0)
    s1 = _write_scene_sidecar(proj, "expA_S1", 3, p99=0.8, mode=0.05, in999=900.0, msp99=800.0)

    e0 = dc.compute_optimize_contrast_edits_per_scene(s0, {"nuclei": 3}, headroom=0.2)
    e1 = dc.compute_optimize_contrast_edits_per_scene(s1, {"nuclei": 3}, headroom=0.2)

    assert e0["const_ch3_out_min"] == f"{0.02:.6g}"
    assert e0["const_ch3_out_max"] == f"{0.4 * 1.2:.6g}"
    assert e0["const_ch3_raw_max"] == str(round(3.13 * 500.0))
    assert e1["const_ch3_out_min"] == f"{0.05:.6g}"
    assert e1["const_ch3_out_max"] == f"{0.8 * 1.2:.6g}"
    assert e1["const_ch3_raw_max"] == str(round(3.13 * 800.0))
    # Same key names, different values -> the per-position variation the design requires.
    assert e0.keys() == e1.keys()
    assert e0["const_ch3_out_max"] != e1["const_ch3_out_max"]


def test_per_scene_uses_p9999_histogram_and_msp99(tmp_path):
    """Per-scene recast honours the OUTPUT P99.99 histogram override and median_slice_p99 base,
    exactly like the plate version — just single-scene."""
    proj = tmp_path / "3500008771"
    hist = {"counts": [9998, 2], "bin_centers": [0.3, 0.9]}
    scene = _write_scene_sidecar(proj, "expA_S0", 3, p99=0.3, mode=0.02, in999=900.0, msp99=500.0, histogram=hist)
    e = dc.compute_optimize_contrast_edits_per_scene(scene, {"nuclei": 3}, headroom=0.2)
    assert e["const_ch3_out_max"] == f"{0.9 * 1.2:.6g}"  # P99.99 (0.9), NOT p99 (0.3)
    assert e["const_ch3_raw_max"] == str(round(3.13 * 500.0))  # mult x median_slice_p99, NOT p99.9
    assert e["denoise_method"] == "Constant Rescaling"


def test_per_scene_returns_empty_when_no_sidecar(tmp_path):
    """A scene dir with no sidecar yields no edits (not a crash)."""
    proj = tmp_path / "3500008771"
    scene = proj / "preprocessed" / dc.STEP_FOLDERS["denoise"] / "expA_S0"
    scene.mkdir(parents=True)
    assert dc.compute_optimize_contrast_edits_per_scene(scene, {"nuclei": 3}) == {}


# ---------------------------------------------------------------------------
# Scene <-> row mapping
# ---------------------------------------------------------------------------


def test_scene_dir_for_row_matches_producer_naming(tmp_path):
    """Row -> scene dir is ``{Path(path).stem}_S{scene_index}`` under the denoise step folder."""
    proj = tmp_path / "3500008771"
    d = dc.scene_dir_for_row(proj, "/data/expA.nd2", 2)
    assert d == proj / "preprocessed" / dc.STEP_FOLDERS["denoise"] / "expA_S2"


def test_iter_scene_dir_rows_pairs_each_row(tmp_path):
    proj = tmp_path / "3500008771"
    rows = [
        {"path": "/data/expA.nd2", "scene_index": 0},
        {"path": "/data/expA.nd2", "scene_index": 1},
        {"path": "", "scene_index": 0},  # blank path -> skipped
    ]
    pairs = dc.iter_scene_dir_rows(proj, rows)
    assert pairs == [
        (proj / "preprocessed" / dc.STEP_FOLDERS["denoise"] / "expA_S0", 0),
        (proj / "preprocessed" / dc.STEP_FOLDERS["denoise"] / "expA_S1", 1),
    ]


def test_iter_scene_dir_rows_defaults_blank_scene_index_to_zero(tmp_path):
    proj = tmp_path / "3500008771"
    pairs = dc.iter_scene_dir_rows(proj, [{"path": "/data/expA.nd2", "scene_index": ""}])
    assert pairs == [(proj / "preprocessed" / dc.STEP_FOLDERS["denoise"] / "expA_S0", 0)]


# ---------------------------------------------------------------------------
# Writer: per-row columns + params-CSV clearing
# ---------------------------------------------------------------------------


def test_write_per_position_contrast_writes_per_row_and_clears_csv(tmp_path):
    proj = tmp_path / "3500008771"
    raw = str(tmp_path / "expA.nd2")
    # Two positions of one multi-scene file with DIFFERENT sidecar stats.
    _write_scene_sidecar(proj, "expA_S0", 3, p99=0.4, mode=0.02, in999=600.0, msp99=500.0)
    _write_scene_sidecar(proj, "expA_S1", 3, p99=0.8, mode=0.05, in999=900.0, msp99=800.0)

    filelist = proj / "paths_csv" / "file_list.csv"
    _make_filelist(filelist, raw, n_scenes=2)
    params_csv = proj / "configs" / "processing_parameters.csv"
    _make_params_csv(params_csv)

    written = dc.write_per_position_contrast(proj, filelist, {"nuclei": 3}, headroom=0.2)

    # Per-row columns present, under the SAME key names, with the correct per-scene values.
    # Read as str so the exact stored text is compared (a numeric column re-parses to float).
    df = pd.read_csv(filelist, keep_default_na=False, na_values=[""], dtype=str)
    for key in ("const_ch3_out_min", "const_ch3_out_max", "const_ch3_raw_max"):
        assert key in df.columns
    assert df.loc[0, "const_ch3_out_max"] == f"{0.4 * 1.2:.6g}"
    assert df.loc[1, "const_ch3_out_max"] == f"{0.8 * 1.2:.6g}"
    assert df.loc[0, "const_ch3_raw_max"] == str(round(3.13 * 500.0))
    assert df.loc[1, "const_ch3_raw_max"] == str(round(3.13 * 800.0))
    # Values land in the right rows -> they differ between rows.
    assert df.loc[0, "const_ch3_out_max"] != df.loc[1, "const_ch3_out_max"]
    assert set(written.keys()) == {0, 1}

    # denoise_method is NOT written per-row (it stays global in the params CSV).
    assert "denoise_method" not in df.columns

    # Params CSV: const_ch3_* keys REMOVED (unset), denoise_method = Constant Rescaling.
    params = load_params_csv(params_csv)
    assert "const_ch3_out_min" not in params
    assert "const_ch3_out_max" not in params
    assert "const_ch3_raw_max" not in params
    assert params["denoise_method"] == "Constant Rescaling"


def test_write_per_position_contrast_no_sidecar_leaves_params_untouched(tmp_path):
    """No scene produced a sidecar (denoise not run / Pass A failed) -> change NOTHING, so a
    pre-denoise 'Optimize (position)' click can't wipe the plate's tuned const_ch from the CSV."""
    proj = tmp_path / "3500008771"
    filelist = proj / "paths_csv" / "file_list.csv"
    _make_filelist(filelist, str(tmp_path / "expA.nd2"), n_scenes=2)  # no sidecars written
    params_csv = proj / "configs" / "processing_parameters.csv"
    _make_params_csv(params_csv)
    before = params_csv.read_text()

    written = dc.write_per_position_contrast(proj, filelist, {"nuclei": 3}, headroom=0.2)

    assert written == {}
    assert params_csv.read_text() == before  # const_ch NOT cleared, denoise_method untouched


def test_write_per_position_contrast_preserves_columns_and_is_idempotent(tmp_path):
    proj = tmp_path / "3500008771"
    raw = str(tmp_path / "expA.nd2")
    _write_scene_sidecar(proj, "expA_S0", 3, p99=0.4, mode=0.02, in999=600.0, msp99=500.0)
    _write_scene_sidecar(proj, "expA_S1", 3, p99=0.8, mode=0.05, in999=900.0, msp99=800.0)

    filelist = proj / "paths_csv" / "file_list.csv"
    _make_filelist(filelist, raw, n_scenes=2)
    params_csv = proj / "configs" / "processing_parameters.csv"
    _make_params_csv(params_csv)

    dc.write_per_position_contrast(proj, filelist, {"nuclei": 3}, headroom=0.2)
    first = pd.read_csv(filelist, keep_default_na=False, na_values=[""])
    # Existing columns preserved.
    for col in ("path", "scene_index", "valid", "selected", "scenes"):
        assert col in first.columns

    # Idempotent: a second run produces the identical filelist and stable params CSV.
    dc.write_per_position_contrast(proj, filelist, {"nuclei": 3}, headroom=0.2)
    second = pd.read_csv(filelist, keep_default_na=False, na_values=[""])
    pd.testing.assert_frame_equal(first, second)
    params = load_params_csv(params_csv)
    assert "const_ch3_out_max" not in params


def test_plate_mode_still_medians_across_scenes(tmp_path):
    """The plate scope is unchanged: it medians across ALL scene sidecars, unlike per-position."""
    proj = tmp_path / "3500008771"
    _write_scene_sidecar(proj, "expA_S0", 3, p99=0.4, mode=0.02, in999=600.0, msp99=500.0)
    _write_scene_sidecar(proj, "expA_S1", 3, p99=0.8, mode=0.05, in999=900.0, msp99=800.0)

    edits = dc.compute_optimize_contrast_edits(proj, {"nuclei": 3}, headroom=0.2)
    # Median across scenes: out_min median(0.02,0.05)=0.035, out_max median(0.4,0.8)=0.6 x 1.2,
    # raw_max = 3.13 x median(500,800)=650.
    assert edits["const_ch3_out_min"] == f"{0.035:.6g}"
    assert edits["const_ch3_out_max"] == f"{0.6 * 1.2:.6g}"
    assert edits["const_ch3_raw_max"] == str(round(3.13 * 650.0))


# ---------------------------------------------------------------------------
# Denoise-runner precedence: per (file, scene) const_ch resolution
# ---------------------------------------------------------------------------


def test_resolve_const_ch_recast_row_wins_over_params_csv():
    """A row with non-empty const_ch columns beats the params-csv value (filelist-row source)."""
    params = {"const_ch3_raw_max": "999", "const_ch3_out_min": "0.01", "const_ch3_out_max": "1.2"}
    row = {"const_ch3_raw_max": "4242", "const_ch3_out_min": "0.05", "const_ch3_out_max": "2.5"}
    source, values = dc.resolve_const_ch_recast(3, row, params)
    assert source == "filelist-row"
    assert values == {"const_ch3_raw_max": "4242", "const_ch3_out_min": "0.05", "const_ch3_out_max": "2.5"}


def test_resolve_const_ch_recast_falls_back_to_params_csv_when_row_empty():
    """An empty/absent row falls back to the params-csv value (params-csv source)."""
    params = {"const_ch3_raw_max": "999", "const_ch3_out_min": "0.01", "const_ch3_out_max": "1.2"}
    source, values = dc.resolve_const_ch_recast(3, {}, params)
    assert source == "params-csv"
    assert values == {"const_ch3_raw_max": "999", "const_ch3_out_min": "0.01", "const_ch3_out_max": "1.2"}


def test_resolve_const_ch_recast_default_when_both_empty():
    """No row value and no params value -> default source, empty values (runner default applies)."""
    source, values = dc.resolve_const_ch_recast(3, None, {})
    assert source == "default"
    assert values == {}


def test_resolve_const_ch_recast_partial_row_fills_blanks_from_params():
    """A row with only some keys keeps the filelist-row source but fills blanks from params-csv."""
    params = {"const_ch3_raw_max": "999", "const_ch3_out_min": "0.01", "const_ch3_out_max": "1.2"}
    row = {"const_ch3_raw_max": "4242"}  # out_min / out_max blank on the row
    source, values = dc.resolve_const_ch_recast(3, row, params)
    assert source == "filelist-row"
    assert values == {"const_ch3_raw_max": "4242", "const_ch3_out_min": "0.01", "const_ch3_out_max": "1.2"}


def test_extract_row_const_ch_from_series_skips_blank_and_non_const_cols():
    """extract_row_const_ch pulls only the non-empty const_ch cells from a pandas Series row."""
    s = pd.Series(
        {
            "path": "x.nd2",
            "scene_index": 0,
            "const_ch0_out_min": "",  # blank -> excluded
            "const_ch3_out_min": "0.03",
            "const_ch3_out_max": "1.5",
            "const_ch3_raw_max": "800",
            "other": "keep-out",
        }
    )
    assert dc.extract_row_const_ch(s) == {
        "const_ch3_out_min": "0.03",
        "const_ch3_out_max": "1.5",
        "const_ch3_raw_max": "800",
    }


def test_extract_row_const_ch_empty_in_plate_mode():
    """A row with no const_ch columns yields an empty dict (plate mode -> no per-row overlay)."""
    assert dc.extract_row_const_ch({"path": "x.nd2", "scene_index": 1}) == {}


def test_resolve_const_ch_params_overlays_row_values():
    """resolve_const_ch_params overlays the filelist-row values onto a copy of params."""
    params = {"denoise_method": "Constant Rescaling", "const_ch3_raw_max": "999", "const_ch3_out_min": "0.01"}
    row = {"const_ch3_raw_max": "4242", "const_ch3_out_min": "0.05", "const_ch3_out_max": "2.5"}
    out = dc.resolve_const_ch_params(params, row, scene_label="expA_S0")
    assert out["const_ch3_raw_max"] == "4242"
    assert out["const_ch3_out_min"] == "0.05"
    assert out["const_ch3_out_max"] == "2.5"
    # Original params dict is not mutated.
    assert params["const_ch3_raw_max"] == "999"


def test_resolve_const_ch_params_plate_mode_no_op():
    """With no per-row columns the returned params has identical const_ch content (byte-identical)."""
    params = {"const_ch3_raw_max": "999", "const_ch3_out_min": "0.01", "const_ch3_out_max": "1.2"}
    out = dc.resolve_const_ch_params(params, None, scene_label="expA_S0")
    assert dc.const_ch_signature(out) == dc.const_ch_signature(params)


def test_resolve_const_ch_params_dynamic_mode_returns_same_object():
    """Dynamic mode (no const_ch anywhere) returns the original params object unchanged."""
    params = {"denoise_method": "Dynamic Rescaling", "denoise_norm": "percentile"}
    assert dc.resolve_const_ch_params(params, None) is params


def test_const_ch_signature_distinguishes_and_matches():
    """const_ch_signature groups identical recasts and separates differing ones (scene batching)."""
    a = {"const_ch3_raw_max": "1", "const_ch3_out_min": "0", "const_ch3_out_max": "2"}
    b = {"const_ch3_raw_max": "9", "const_ch3_out_min": "0", "const_ch3_out_max": "2"}
    assert dc.const_ch_signature(a) == dc.const_ch_signature(dict(a))
    assert dc.const_ch_signature(a) != dc.const_ch_signature(b)


def test_build_denoise_command_uses_resolved_row_const_ch(tmp_path):
    """The command builder emits the RESOLVED per-row const_ch values (filelist-row wins)."""
    from bfs2.preprocessing import denoise as dn

    params = {
        "denoise_method": "Constant Rescaling",
        "denoise_channels": "3",
        "cp3_env_type": "conda",
        "cp3_env_name": "bfs2-cp3",
        "const_ch3_raw_max": "999",  # plate value that the row must override
        "const_ch3_out_min": "0.01",
        "const_ch3_out_max": "1.2",
    }
    row = {"const_ch3_raw_max": "4242", "const_ch3_out_min": "0.05", "const_ch3_out_max": "2.5"}
    resolved = dc.resolve_const_ch_params(params, row, scene_label="expA_S3")
    cmd = dn.build_denoise_command(raw_path=str(tmp_path / "x_S3"), output_dir=tmp_path / "out", params=resolved)
    assert cmd is not None
    s = " ".join(cmd)
    assert "--ch3_raw_max 4242" in s
    assert "--ch3_out_min 0.05" in s
    assert "--ch3_out_max 2.5" in s
    # The plate value is gone. Compare whole arguments: the tmp_path (pytest-<n>) can itself hold "999".
    assert "999" not in cmd


def test_build_denoise_command_plate_value_when_no_row(tmp_path):
    """With no per-row columns the builder still emits the params-csv (plate) const_ch value."""
    from bfs2.preprocessing import denoise as dn

    params = {
        "denoise_method": "Constant Rescaling",
        "denoise_channels": "3",
        "cp3_env_type": "conda",
        "cp3_env_name": "bfs2-cp3",
        "const_ch3_raw_max": "999",
        "const_ch3_out_min": "0.01",
        "const_ch3_out_max": "1.2",
    }
    resolved = dc.resolve_const_ch_params(params, None, scene_label="expA_S3")
    cmd = dn.build_denoise_command(raw_path=str(tmp_path / "x_S3"), output_dir=tmp_path / "out", params=resolved)
    assert cmd is not None
    assert "--ch3_raw_max 999" in " ".join(cmd)

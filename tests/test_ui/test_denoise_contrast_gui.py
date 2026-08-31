"""Tests that the preprocessing page's per-plate "optimize contrast" GUI helper lands the SAME
``const_ch`` recast as the headless bat run.

``gui_optimize_contrast_edits`` resolves nuclei/cyto roles from the page params and delegates to the
canonical ``bfs2.preprocessing.denoise_contrast.compute_optimize_contrast_edits``. These tests pin
that delegation so the GUI auto-stretch never drifts from ``bfs2/tools/batch_norm.py`` /
``7_batch_norm.bat``. The page module imports Streamlit at import time, so the whole module is
guarded with ``importorskip``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from bfs2.preprocessing import denoise_contrast as dc  # noqa: E402
from bfs2.ui.streamlit_app.pages import preprocessing as page  # noqa: E402

pytestmark = pytest.mark.unit


def _write_float_stats(project_dir: Path, ch: int, samples, *, msp99=None, histogram=None) -> None:
    """Write per-scene denoise ``float_stats_ch{ch}.json`` sidecars (mirrors the headless test)."""
    dn = project_dir / "preprocessed" / dc.STEP_FOLDERS["denoise"]
    for i, (p99, mode, in999) in enumerate(samples):
        scene = dn / f"00{i}_x_S0"
        scene.mkdir(parents=True, exist_ok=True)
        d: dict = {"p99": p99, "mode": mode, "input_stats": {"p99.9": in999}}
        if msp99 is not None:
            d["input_stats"]["median_slice_p99"] = msp99
        if histogram is not None:
            d["histogram"] = histogram
        (scene / f"float_stats_ch{ch}.json").write_text(json.dumps({str(ch): d}))


def test_gui_optimize_contrast_edits_matches_headless_nuclei_and_cyto(tmp_path):
    """GUI helper returns IDENTICAL const_ch edits to the headless compute_optimize_contrast_edits."""
    proj = tmp_path / "3500008771"
    hist = {"counts": [9998, 2], "bin_centers": [0.3, 0.9]}
    _write_float_stats(proj, 3, [(0.3, 0.02, 900.0), (0.35, 0.03, 950.0)], msp99=500.0, histogram=hist)
    _write_float_stats(proj, 0, [(0.4, 0.05, 300.0)], msp99=480.0, histogram=hist)

    # GUI resolves roles from these two params; headless is given the same roles explicitly.
    params = {"nuclei_channel_index": "3", "cyto_channel_index": "0"}
    gui_edits = page.gui_optimize_contrast_edits(proj, params)
    headless_edits = dc.compute_optimize_contrast_edits(proj, {"nuclei": 3, "cyto": 0}, headroom=dc.DEFAULT_HEADROOM)

    assert gui_edits == headless_edits
    assert gui_edits  # both FL channels produced edits
    assert gui_edits["denoise_method"] == "Constant Rescaling"
    assert set(gui_edits) >= {
        "const_ch3_raw_max",
        "const_ch3_out_min",
        "const_ch3_out_max",
        "const_ch0_raw_max",
    }


def test_gui_optimize_contrast_edits_ignores_unset_cyto_role(tmp_path):
    """A missing/negative cyto_channel_index resolves to nuclei-only roles, matching headless."""
    proj = tmp_path / "3500008771"
    _write_float_stats(proj, 3, [(0.4, 0.02, 684.0), (0.6, 0.04, 720.0)])

    params = {"nuclei_channel_index": "3", "cyto_channel_index": "-1"}
    gui_edits = page.gui_optimize_contrast_edits(proj, params)
    headless_edits = dc.compute_optimize_contrast_edits(proj, {"nuclei": 3}, headroom=dc.DEFAULT_HEADROOM)

    assert gui_edits == headless_edits
    assert not any(k.startswith("const_ch0") for k in gui_edits)


def test_gui_optimize_contrast_edits_no_sidecars_is_empty(tmp_path):
    """No denoise sidecars -> empty edits (the button then leaves the CSV recast untouched)."""
    params = {"nuclei_channel_index": "3", "cyto_channel_index": "0"}
    assert page.gui_optimize_contrast_edits(tmp_path / "nope", params) == {}


# ---------------------------------------------------------------------------
# Per-position GUI scope
# ---------------------------------------------------------------------------


def test_gui_contrast_roles_resolves_nuclei_and_cyto():
    """The shared roles resolver reads nuclei/cyto from the page params, dropping negatives."""
    assert page._gui_contrast_roles({"nuclei_channel_index": "3", "cyto_channel_index": "0"}) == {
        "nuclei": 3,
        "cyto": 0,
    }
    assert page._gui_contrast_roles({"nuclei_channel_index": "3", "cyto_channel_index": "-1"}) == {"nuclei": 3}


def test_gui_write_per_position_contrast_writes_filelist_and_clears_csv(tmp_path):
    """The per-position GUI helper delegates to the shared writer: per-row filelist columns under the
    SAME key names + cleared params-CSV const_ch keys, matching the headless position scope."""
    import pandas as pd

    from bfs2.config.params_io import load_params_csv, save_params_csv

    proj = tmp_path / "3500008771"
    # Two positions of one file with DIFFERENT sidecar stats.
    dn = proj / "preprocessed" / dc.STEP_FOLDERS["denoise"]
    raw = str(tmp_path / "expA.nd2")
    for si, (p99, mode, in999, msp99) in ((0, (0.4, 0.02, 600.0, 500.0)), (1, (0.8, 0.05, 900.0, 800.0))):
        scene = dn / f"expA_S{si}"
        scene.mkdir(parents=True, exist_ok=True)
        (scene / "float_stats_ch3.json").write_text(
            json.dumps({"3": {"p99": p99, "mode": mode, "input_stats": {"p99.9": in999, "median_slice_p99": msp99}}})
        )

    filelist = proj / "paths_csv" / "file_list.csv"
    filelist.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"path": raw, "scene_index": 0, "selected": True}, {"path": raw, "scene_index": 1, "selected": True}]
    ).to_csv(filelist, index=False)

    params_csv = proj / "configs" / "processing_parameters.csv"
    save_params_csv(
        params_csv,
        [
            {"Parameter": "const_ch3_raw_max", "Value": "2000", "Stage": "denoise", "Description": ""},
            {"Parameter": "const_ch3_out_min", "Value": "0.01", "Stage": "denoise", "Description": ""},
            {"Parameter": "const_ch3_out_max", "Value": "0.5", "Stage": "denoise", "Description": ""},
        ],
        backup=False,
    )

    params = {"nuclei_channel_index": "3", "cyto_channel_index": "-1"}
    written, channels = page.gui_write_per_position_contrast(proj, filelist, params, params_csv)

    assert channels == [3]
    assert set(written.keys()) == {0, 1}
    df = pd.read_csv(filelist, keep_default_na=False, na_values=[""], dtype=str)
    assert df.loc[0, "const_ch3_out_max"] != df.loc[1, "const_ch3_out_max"]
    resolved = load_params_csv(params_csv)
    assert "const_ch3_out_max" not in resolved  # cleared -> value lives only in the filelist rows
    assert resolved["denoise_method"] == "Constant Rescaling"


def test_recast_uses_tile_levels_reads_registered_key():
    """CSV strings are truthy — 'False' must resolve False; default is off."""
    from bfs2.ui.streamlit_app.pages.preprocessing import _recast_uses_tile_levels

    assert _recast_uses_tile_levels({}) is False
    assert _recast_uses_tile_levels({"denoise_recast_use_tile_levels": "False"}) is False
    assert _recast_uses_tile_levels({"denoise_recast_use_tile_levels": "True"}) is True
    assert _recast_uses_tile_levels({"denoise_recast_use_tile_levels": " true "}) is True

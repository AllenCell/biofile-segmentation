"""Tests that the preprocessing page's per-plate "optimize contrast" GUI helper lands the SAME
``const_ch`` recast as the headless bat run.

``gui_optimize_contrast_edits`` resolves nuclei/cyto roles from the page params and delegates to the
canonical ``bfs2.preprocessing.denoise_contrast.compute_optimize_contrast_edits``. These tests pin
that delegation so the GUI auto-stretch never drifts from ``scripts/batch_norm.py`` /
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

"""Tests for the Features-page channel index detection helper.

Covers ``_detect_channel_indices`` in
``bfs2.ui.streamlit_app.pages.features``. The helper resolves the union of
channel indices across selected input sources, with fallbacks to expected
indices for sources whose directories don't yet exist on disk (e.g.,
pipeline configured but not run). Label-free virtual indices live above
the real channel count and must be enumerated separately.
"""

from __future__ import annotations

from pathlib import Path

import pytest


def _make_tif(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


@pytest.mark.unit
def test_detect_channel_indices_real_only(tmp_path: Path) -> None:
    """Real-channel source on disk → indices come straight from filenames."""
    from bfs2.ui.streamlit_app.pages.features import _detect_channel_indices

    src = tmp_path / "preprocessed" / "FixedOffsetCorrected_Crop" / "scene1"
    _make_tif(src / "scene1_C0_T0001.tif")
    _make_tif(src / "scene1_C1_T0001.tif")

    indices = _detect_channel_indices(
        tmp_path,
        ["preprocessed/FixedOffsetCorrected_Crop"],
        {"channel_count": "2"},
    )

    assert indices == {0, 1}


@pytest.mark.unit
def test_detect_channel_indices_label_free_only(tmp_path: Path) -> None:
    """LabelFree source on disk → high virtual indices (C3, C4) are returned, not collapsed to a count."""
    from bfs2.ui.streamlit_app.pages.features import _detect_channel_indices

    src = tmp_path / "preprocessed" / "LabelFree_Crop" / "scene1"
    _make_tif(src / "scene1_C3_T0001.tif")
    _make_tif(src / "scene1_C4_T0001.tif")

    indices = _detect_channel_indices(
        tmp_path,
        ["preprocessed/LabelFree_Crop"],
        {"channel_count": "3"},
    )

    assert indices == {3, 4}


@pytest.mark.unit
def test_detect_channel_indices_union(tmp_path: Path) -> None:
    """Real + LabelFree sources together → union of both index sets, scanned independently."""
    from bfs2.ui.streamlit_app.pages.features import _detect_channel_indices

    real = tmp_path / "preprocessed" / "FixedOffsetCorrected_Crop" / "scene1"
    _make_tif(real / "scene1_C0_T0001.tif")
    _make_tif(real / "scene1_C1_T0001.tif")

    lf = tmp_path / "preprocessed" / "LabelFree_Crop" / "scene1"
    _make_tif(lf / "scene1_C3_T0001.tif")
    _make_tif(lf / "scene1_C4_T0001.tif")

    indices = _detect_channel_indices(
        tmp_path,
        ["preprocessed/FixedOffsetCorrected_Crop", "preprocessed/LabelFree_Crop"],
        {"channel_count": "3"},
    )

    assert indices == {0, 1, 3, 4}


@pytest.mark.unit
def test_detect_channel_indices_pending_lf_uses_param_indices(tmp_path: Path) -> None:
    """LabelFree source pending (no files yet) → explicit lf_*_channel_index params seed the set."""
    from bfs2.ui.streamlit_app.pages.features import _detect_channel_indices

    # LabelFree dir does not exist — fall back to params.
    indices = _detect_channel_indices(
        tmp_path,
        ["preprocessed/LabelFree_Crop"],
        {
            "channel_count": "2",
            "lf_nuclei_channel_index": "2",
            "lf_cell_channel_index": "3",
        },
    )

    assert indices == {2, 3}


@pytest.mark.unit
def test_detect_channel_indices_pending_lf_uses_model_default(tmp_path: Path) -> None:
    """LabelFree pending + no explicit indices → channel_count + LF_MODEL_INDEX defaults seed the set."""
    from bfs2.ui.streamlit_app.pages.features import _detect_channel_indices

    # LabelFree dir does not exist and lf_*_channel_index params are unset —
    # fall back to label_free_models + channel_count.
    indices = _detect_channel_indices(
        tmp_path,
        ["preprocessed/LabelFree_Crop"],
        {"channel_count": "3", "label_free_models": "nuclei,cell"},
    )

    assert indices == {3, 4}


@pytest.mark.unit
def test_detect_channel_indices_pending_real(tmp_path: Path) -> None:
    """Real source pending (no files yet) → range(channel_count) seeds the set."""
    from bfs2.ui.streamlit_app.pages.features import _detect_channel_indices

    # FixedOffsetCorrected dir does not exist — fall back to range(channel_count).
    indices = _detect_channel_indices(
        tmp_path,
        ["preprocessed/FixedOffsetCorrected_Crop"],
        {"channel_count": "3"},
    )

    assert indices == {0, 1, 2}


@pytest.mark.unit
def test_detect_channel_indices_empty_sources(tmp_path: Path) -> None:
    """No sources selected → empty set regardless of channel_count param."""
    from bfs2.ui.streamlit_app.pages.features import _detect_channel_indices

    assert _detect_channel_indices(tmp_path, [], {"channel_count": "3"}) == set()


@pytest.mark.unit
def test_resolve_channel_display_name_real() -> None:
    """Real-channel indices resolve to their ch{i}_name; unknown indices fall back to 'Channel {i}'."""
    from bfs2.ui.streamlit_app.pages.features import _resolve_channel_display_name

    params = {"ch0_name": "DAPI", "ch1_name": "GFP"}
    assert _resolve_channel_display_name(0, params) == "DAPI"
    assert _resolve_channel_display_name(1, params) == "GFP"
    assert _resolve_channel_display_name(5, params) == "Channel 5"


@pytest.mark.unit
def test_resolve_channel_display_name_label_free() -> None:
    """Indices matching explicit lf_*_channel_index render as 'Label-Free Nuclei/Cell (Cn)'."""
    from bfs2.ui.streamlit_app.pages.features import _resolve_channel_display_name

    params = {
        "ch0_name": "DAPI",
        "lf_nuclei_channel_index": "2",
        "lf_cell_channel_index": "3",
    }
    assert _resolve_channel_display_name(2, params) == "Label-Free Nuclei (C2)"
    assert _resolve_channel_display_name(3, params) == "Label-Free Cell (C3)"
    # Real channel still resolves to its name when its index is below the LF range.
    assert _resolve_channel_display_name(0, params) == "DAPI"


@pytest.mark.unit
def test_detect_channel_indices_picks_up_tiff_extension(tmp_path: Path) -> None:
    """`.tiff` files (with two ``f``) must be detected as well as ``.tif``."""
    from bfs2.ui.streamlit_app.pages.features import _detect_channel_indices

    src = tmp_path / "preprocessed" / "Raw" / "scene1"
    _make_tif(src / "scene1_C0_T0001.tif")
    _make_tif(src / "scene1_C1_T0001.tiff")

    indices = _detect_channel_indices(tmp_path, ["preprocessed/Raw"], {"channel_count": "2"})
    assert indices == {0, 1}


@pytest.mark.unit
def test_detect_channel_indices_partial_lf_config(tmp_path: Path) -> None:
    """Only one explicit LF index set + label_free_models lists both → both backfilled."""
    from bfs2.ui.streamlit_app.pages.features import _detect_channel_indices

    # LabelFree dir not on disk; explicit nuclei index, cell index missing.
    indices = _detect_channel_indices(
        tmp_path,
        ["preprocessed/LabelFree_Crop"],
        {
            "channel_count": "2",
            "lf_nuclei_channel_index": "5",  # explicit -> 5
            # lf_cell_channel_index missing
            "label_free_models": "nuclei,cell",  # cell expected -> channel_count + 1 = 3
        },
    )
    assert indices == {3, 5}


@pytest.mark.unit
def test_resolve_channel_display_name_lf_from_model_defaults() -> None:
    """Display names must work when LF indices come from ``label_free_models`` fallback."""
    from bfs2.ui.streamlit_app.pages.features import _resolve_channel_display_name

    params = {
        "ch0_name": "DAPI",
        "ch1_name": "GFP",
        "ch2_name": "Cy5",
        "channel_count": "3",
        "label_free_models": "nuclei,cell",
        # No explicit lf_*_channel_index — defaults to C3 (nuclei) and C4 (cell).
    }
    assert _resolve_channel_display_name(3, params) == "Label-Free Nuclei (C3)"
    assert _resolve_channel_display_name(4, params) == "Label-Free Cell (C4)"
    assert _resolve_channel_display_name(0, params) == "DAPI"


@pytest.mark.unit
def test_resolve_lf_channel_indices_partial_explicit() -> None:
    """Explicit nuclei override + cell from default returns both, independently."""
    from bfs2.ui.streamlit_app.pages.features import _resolve_lf_channel_indices

    nuclei, cell = _resolve_lf_channel_indices(
        {
            "channel_count": "2",
            "lf_nuclei_channel_index": "5",
            "label_free_models": "nuclei,cell",
        }
    )
    assert nuclei == 5
    assert cell == 3  # channel_count + 1


@pytest.mark.unit
def test_resolve_lf_channel_indices_only_nuclei_model() -> None:
    """Nuclei-only model config returns (channel_count, None)."""
    from bfs2.ui.streamlit_app.pages.features import _resolve_lf_channel_indices

    nuclei, cell = _resolve_lf_channel_indices({"channel_count": "3", "label_free_models": "nuclei"})
    assert nuclei == 3
    assert cell is None

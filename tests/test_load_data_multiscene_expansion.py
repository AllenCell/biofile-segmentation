"""Tests for ``_expand_paths_to_per_scene_rows`` (CSV multiscene expansion).

When users upload a CSV of paths or scan a directory, multi-scene files
(ND2 / CZI) must be enumerated into one row per scene — matching the
contract that ``render_single_file_mode`` and the CLI's
``filelist_generator._expand_single_file`` both produce.

These tests cover the helper added to fix a v2.13.0 regression where CSV
mode produced only one row per file with ``scenes: "all"``, so the file
table's "Select All" button could only select the first scene of each
multi-scene file and the generated file list never had per-scene rows.
"""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest


@pytest.mark.unit
class TestExpandPathsToPerSceneRows:
    """Pure-function tests for the CSV→per-scene expansion helper."""

    def test_empty_dataframe_is_returned_unchanged(self):
        from bfs2.ui.streamlit_app.pages.load_data import _expand_paths_to_per_scene_rows

        df = pd.DataFrame()
        assert _expand_paths_to_per_scene_rows(df) is df

    def test_already_expanded_dataframe_is_noop(self):
        """A CSV with populated scene_index is already-expanded and must pass through."""
        from bfs2.ui.streamlit_app.pages.load_data import _expand_paths_to_per_scene_rows

        df = pd.DataFrame(
            [
                {"path": "/x.nd2", "scene_index": 0, "selected": True},
                {"path": "/x.nd2", "scene_index": 1, "selected": True},
            ]
        )
        result = _expand_paths_to_per_scene_rows(df)
        assert result is df

    def test_skeleton_multiscene_expands_to_one_row_per_scene(self):
        """4 multi-scene files × 3 scenes each → 12 rows with correct scene_index values."""
        from bfs2.ui.streamlit_app.pages import load_data

        fake_meta = {
            "num_scenes": 3,
            "scene_names": ["A1", "B2", "C3"],
            "estimated_well_ids": ["W1", "W2", "W3"],
        }
        skeleton = pd.DataFrame([{"path": f"/file{i}.nd2", "selected": True, "br_path": ""} for i in range(4)])
        with (
            patch.object(load_data, "safe_path_exists", return_value=True),
            patch.object(load_data, "is_url_path", return_value=False),
            patch.object(load_data, "get_cached_metadata", return_value=fake_meta),
            patch.object(load_data, "get_state", return_value="nd2_direct"),
        ):
            result = load_data._expand_paths_to_per_scene_rows(skeleton)

        assert len(result) == 12
        # Each file emits scenes 0, 1, 2 in order
        per_file = result.groupby("path")["scene_index"].apply(list).to_dict()
        for path, indices in per_file.items():
            assert indices == [0, 1, 2], f"{path} got {indices}"
        # Scene labels include estimated well IDs (per _scene_display_label)
        assert "A1 [W1]" in result["scenes"].tolist()
        assert "C3 [W3]" in result["scenes"].tolist()
        # All scenes inherit the per-file "selected" value (so Select All works)
        assert result["selected"].all()

    def test_skeleton_with_unselected_file_preserves_unselected_for_all_scenes(self):
        """Per-file selected=False propagates to every scene of that file."""
        from bfs2.ui.streamlit_app.pages import load_data

        fake_meta = {"num_scenes": 2, "scene_names": ["S0", "S1"], "estimated_well_ids": []}
        skeleton = pd.DataFrame(
            [
                {"path": "/yes.nd2", "selected": True, "br_path": ""},
                {"path": "/no.nd2", "selected": False, "br_path": ""},
            ]
        )
        with (
            patch.object(load_data, "safe_path_exists", return_value=True),
            patch.object(load_data, "is_url_path", return_value=False),
            patch.object(load_data, "get_cached_metadata", return_value=fake_meta),
            patch.object(load_data, "get_state", return_value="nd2_direct"),
        ):
            result = load_data._expand_paths_to_per_scene_rows(skeleton)

        assert len(result) == 4
        sel_by_path = result.groupby("path")["selected"].apply(set).to_dict()
        assert sel_by_path["/yes.nd2"] == {True}
        assert sel_by_path["/no.nd2"] == {False}

    def test_skeleton_preserves_per_file_metadata_across_scenes(self):
        """br_path / tp_start / tp_end / channels carry over from skeleton to all scene rows."""
        from bfs2.ui.streamlit_app.pages import load_data

        fake_meta = {"num_scenes": 2, "scene_names": ["S0", "S1"], "estimated_well_ids": []}
        skeleton = pd.DataFrame(
            [
                {
                    "path": "/x.nd2",
                    "selected": True,
                    "br_path": "/br.tif",
                    "tp_start": 5,
                    "tp_end": 10,
                    "channels": "0,1",
                },
            ]
        )
        with (
            patch.object(load_data, "safe_path_exists", return_value=True),
            patch.object(load_data, "is_url_path", return_value=False),
            patch.object(load_data, "get_cached_metadata", return_value=fake_meta),
            patch.object(load_data, "get_state", return_value="nd2_direct"),
        ):
            result = load_data._expand_paths_to_per_scene_rows(skeleton)

        assert len(result) == 2
        assert (result["br_path"] == "/br.tif").all()
        assert (result["tp_start"] == 5).all()
        assert (result["tp_end"] == 10).all()
        assert (result["channels"] == "0,1").all()

    def test_skeleton_preserves_bead_path_across_scenes(self):
        """bead_path carries over from skeleton to every scene row (fixed-shape row-drop gotcha)."""
        from bfs2.ui.streamlit_app.pages import load_data

        fake_meta = {"num_scenes": 2, "scene_names": ["S0", "S1"], "estimated_well_ids": []}
        skeleton = pd.DataFrame(
            [
                {
                    "path": "/x.nd2",
                    "selected": True,
                    "br_path": "/br.tif",
                    "bead_path": "/beads.nd2",
                },
            ]
        )
        with (
            patch.object(load_data, "safe_path_exists", return_value=True),
            patch.object(load_data, "is_url_path", return_value=False),
            patch.object(load_data, "get_cached_metadata", return_value=fake_meta),
            patch.object(load_data, "get_state", return_value="nd2_direct"),
        ):
            result = load_data._expand_paths_to_per_scene_rows(skeleton)

        assert len(result) == 2
        assert "bead_path" in result.columns
        assert (result["bead_path"] == "/beads.nd2").all()

    def test_skeleton_without_bead_path_column_yields_blank(self):
        """A skeleton lacking bead_path still emits the column (blank), not a KeyError."""
        from bfs2.ui.streamlit_app.pages import load_data

        fake_meta = {"num_scenes": 1, "scene_names": ["S0"], "estimated_well_ids": []}
        skeleton = pd.DataFrame([{"path": "/x.nd2", "selected": True, "br_path": ""}])
        with (
            patch.object(load_data, "safe_path_exists", return_value=True),
            patch.object(load_data, "is_url_path", return_value=False),
            patch.object(load_data, "get_cached_metadata", return_value=fake_meta),
            patch.object(load_data, "get_state", return_value="nd2_direct"),
        ):
            result = load_data._expand_paths_to_per_scene_rows(skeleton)

        assert "bead_path" in result.columns
        assert (result["bead_path"] == "").all()

    def test_skeleton_missing_file_falls_back_to_single_scene_row(self):
        """If metadata can't be read, helper still emits one row (scene 0) — never zero."""
        from bfs2.ui.streamlit_app.pages import load_data

        skeleton = pd.DataFrame([{"path": "/missing.nd2", "selected": True, "br_path": ""}])
        with (
            patch.object(load_data, "safe_path_exists", return_value=False),
            patch.object(load_data, "is_url_path", return_value=False),
            patch.object(load_data, "get_state", return_value="nd2_direct"),
        ):
            result = load_data._expand_paths_to_per_scene_rows(skeleton)

        assert len(result) == 1
        assert int(result.iloc[0]["scene_index"]) == 0

    def test_skeleton_prefetches_metadata_concurrently_before_row_loop(self):
        """Distinct files are warmed via the concurrent prefetch, not read one-at-a-time.

        Regression: the multithreaded reader (_read_metadata_concurrent) was only
        wired into the metadata-sync path, so loading a filelist of many distinct
        files still read each one sequentially in this expansion loop. The prefetch
        must be invoked once with the full set of unique, existing paths.
        """
        from bfs2.ui.streamlit_app.pages import load_data

        fake_meta = {"num_scenes": 1, "scene_names": ["S0"], "estimated_well_ids": []}
        # Include a duplicate path to confirm the prefetch de-dupes.
        skeleton = pd.DataFrame(
            [{"path": p, "selected": True, "br_path": ""} for p in ["/f0.nd2", "/f1.nd2", "/f2.nd2", "/f0.nd2"]]
        )
        with (
            patch.object(load_data, "safe_path_exists", return_value=True),
            patch.object(load_data, "is_url_path", return_value=False),
            patch.object(load_data, "get_cached_metadata", return_value=fake_meta),
            patch.object(load_data, "get_state", return_value="nd2_direct"),
            patch.object(
                load_data,
                "_read_metadata_concurrent",
                wraps=load_data._read_metadata_concurrent,
            ) as spy,
        ):
            result = load_data._expand_paths_to_per_scene_rows(skeleton)

        assert len(result) == 4  # 4 skeleton rows × 1 scene each
        spy.assert_called_once()
        prefetched = spy.call_args.args[0]
        assert set(prefetched) == {"/f0.nd2", "/f1.nd2", "/f2.nd2"}  # unique, existing paths

    def test_skeleton_missing_files_skip_the_prefetch(self):
        """Non-existent (and non-URL) paths are excluded from the concurrent prefetch."""
        from bfs2.ui.streamlit_app.pages import load_data

        skeleton = pd.DataFrame([{"path": "/missing.nd2", "selected": True, "br_path": ""}])
        with (
            patch.object(load_data, "safe_path_exists", return_value=False),
            patch.object(load_data, "is_url_path", return_value=False),
            patch.object(load_data, "get_state", return_value="nd2_direct"),
            patch.object(load_data, "_read_metadata_concurrent") as spy,
        ):
            result = load_data._expand_paths_to_per_scene_rows(skeleton)

        assert len(result) == 1
        spy.assert_not_called()

    def test_expanded_dataframe_has_pipeline_contract_columns(self):
        """Output columns must match what the file-table and crop UI expect."""
        from bfs2.ui.streamlit_app.pages import load_data

        fake_meta = {"num_scenes": 1, "scene_names": ["S0"], "estimated_well_ids": []}
        skeleton = pd.DataFrame([{"path": "/x.nd2", "selected": True, "br_path": ""}])
        with (
            patch.object(load_data, "safe_path_exists", return_value=True),
            patch.object(load_data, "is_url_path", return_value=False),
            patch.object(load_data, "get_cached_metadata", return_value=fake_meta),
            patch.object(load_data, "get_state", return_value="nd2_direct"),
        ):
            result = load_data._expand_paths_to_per_scene_rows(skeleton)

        required = {
            "path",
            "br_path",
            "scene_index",
            "valid",
            "selected",
            "scenes",
            "tp_start",
            "tp_end",
            "channels",
            "crop_z_min",
            "crop_z_max",
            "crop_y_min",
            "crop_y_max",
            "crop_x_min",
            "crop_x_max",
        }
        missing = required - set(result.columns)
        assert not missing, f"missing columns: {missing}"


@pytest.mark.unit
def test_skeleton_plate_columns_reach_every_scene_row():
    """The GUI expander carries plate cells like the CLI one, and refuses one well for many scenes."""
    from bfs2.ui.streamlit_app.pages import load_data

    skeleton = pd.DataFrame([{"path": "/p.nd2", "selected": True, "Metadata_Plate": "0012345", "Metadata_Well": "b3"}])
    patches = (
        patch.object(load_data, "safe_path_exists", return_value=True),
        patch.object(load_data, "is_url_path", return_value=False),
        patch.object(load_data, "get_state", return_value="nd2_direct"),
    )
    one_scene = {"num_scenes": 1, "scene_names": ["S0"]}
    with patches[0], patches[1], patches[2], patch.object(load_data, "get_cached_metadata", return_value=one_scene):
        result = load_data._expand_paths_to_per_scene_rows(skeleton)
    assert result.loc[0, "Metadata_Plate"] == "0012345"
    assert result.loc[0, "Metadata_Well"] == "B03"

    three = {"num_scenes": 3, "scene_names": ["A", "B", "C"]}
    with patches[0], patches[1], patches[2], patch.object(load_data, "get_cached_metadata", return_value=three):
        with pytest.raises(ValueError, match="3 scenes"):
            load_data._expand_paths_to_per_scene_rows(skeleton)


def test_a_skeleton_that_cannot_be_expanded_fails_softly(monkeypatch, tmp_path):
    """One well for a three-scene file is refused like every other load error: False plus st.error, no traceback."""
    from contextlib import nullcontext

    from bfs2.ui.streamlit_app.pages import load_data

    csv_path = tmp_path / "paths.csv"
    pd.DataFrame([{"path": "/p.nd2", "Metadata_Plate": "P1", "Metadata_Well": "A1"}]).to_csv(csv_path, index=False)
    errors: list[str] = []
    monkeypatch.setattr(load_data.st, "error", errors.append)
    monkeypatch.setattr(load_data.st, "spinner", lambda *a, **k: nullcontext())
    three = {"num_scenes": 3, "scene_names": ["A", "B", "C"]}
    with (
        patch.object(load_data, "safe_path_exists", return_value=True),
        patch.object(load_data, "is_url_path", return_value=False),
        patch.object(load_data, "get_state", return_value="nd2_direct"),
        patch.object(load_data, "get_cached_metadata", return_value=three),
    ):
        assert load_data._load_file_list_csv_into_state(csv_path, show_feedback=True) is False
    assert errors and errors[0].startswith("Could not load the file list paths.csv") and "3 scenes" in errors[0]


@pytest.mark.unit
def test_a_file_list_that_cannot_expand_returns_false_instead_of_raising(tmp_path, monkeypatch):
    """One Metadata_Well for a multi-scene file raises ValueError during expansion; the
    page loader reports it and returns False rather than ending the script run."""
    from bfs2.ui.streamlit_app.pages import load_data

    def refuse(_df):
        raise ValueError("Metadata_Well A01 is given for a.czi, which holds 3 scenes")

    monkeypatch.setattr(load_data, "_expand_paths_to_per_scene_rows", refuse)
    csv_path = tmp_path / "files.csv"
    csv_path.write_text("path,Metadata_Well\na.czi,A01\n", encoding="utf-8")
    assert load_data._load_file_list_csv_into_state(csv_path, show_feedback=False) is False

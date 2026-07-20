"""WPS-H17 regression tests: Pipeline Run-tab flag persistence, removed
visualize stage, and the scene filter actually changing the built file_infos.

The widgets themselves are too coupled to Streamlit to drive headless, so the
persistence half is proven via the same CSV round-trip the ``sm.*`` on_change
callbacks perform (``update_params_in_csv`` -> ``load_params_csv`` ->
``get_param``). The scene-filter half is proven directly through the pure
``_build_file_infos`` / ``_filter_dataset_paths_by_scene`` helpers.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bfs2.config.params_io import (
    ensure_default_params,
    get_param,
    load_params_csv,
    update_params_in_csv,
)


# --------------------------------------------------------------------------- #
# H17a — Run-tab flags persist / hydrate via the CSV round-trip
# --------------------------------------------------------------------------- #
@pytest.mark.unit
class TestRunTabFlagRoundTrip:
    def _roundtrip(self, csv_path: Path, key: str, persisted: str, default):
        # Persist exactly as the sm.* on_change callback would (str values).
        update_params_in_csv(csv_path, {key: persisted}, backup=False)
        params = load_params_csv(csv_path)
        return get_param(params, key, default)

    def test_pipeline_dry_run_survives_reload(self, tmp_path: Path) -> None:
        csv = tmp_path / "params.csv"
        ensure_default_params(csv)
        assert self._roundtrip(csv, "pipeline_dry_run", "true", False) is True
        assert self._roundtrip(csv, "pipeline_dry_run", "false", False) is False

    def test_pipeline_force_rerun_survives_reload(self, tmp_path: Path) -> None:
        csv = tmp_path / "params.csv"
        ensure_default_params(csv)
        assert self._roundtrip(csv, "pipeline_force_rerun", "true", False) is True

    def test_pipeline_checkpoints_survives_reload(self, tmp_path: Path) -> None:
        csv = tmp_path / "params.csv"
        ensure_default_params(csv)
        # Default-on flag must read back False once persisted False (not silently re-defaulted).
        assert self._roundtrip(csv, "pipeline_checkpoints", "false", True) is False
        assert self._roundtrip(csv, "pipeline_checkpoints", "true", True) is True

    def test_pipeline_continue_from_survives_reload(self, tmp_path: Path) -> None:
        csv = tmp_path / "params.csv"
        ensure_default_params(csv)
        assert self._roundtrip(csv, "pipeline_continue_from", "segmentation", "beginning") == "segmentation"

    def test_run_tab_flag_keys_registered_in_defaults(self, tmp_path: Path) -> None:
        # Foundation registered all four keys; a fresh defaults CSV must hold them.
        csv = tmp_path / "params.csv"
        params = ensure_default_params(csv)
        for key in (
            "pipeline_dry_run",
            "pipeline_force_rerun",
            "pipeline_checkpoints",
            "pipeline_continue_from",
        ):
            assert key in params


# --------------------------------------------------------------------------- #
# H17b — the non-functional "visualize" stage is gone
# --------------------------------------------------------------------------- #
@pytest.mark.unit
class TestVisualizeStageRemoved:
    def test_visualize_not_in_stage_mapping(self) -> None:
        from bfs2.ui.streamlit_app.pages.pipeline import PIPELINE_STAGE_MAPPING

        cli_stages = [cli for _, _, cli in PIPELINE_STAGE_MAPPING]
        assert "visualize" not in cli_stages

    def test_visualize_step_toggle_removed_from_steps_tab(self) -> None:
        # The steps list lives in render_steps_tab; assert the source no longer
        # offers a visualize toggle (which mapped to nothing).
        import inspect

        from bfs2.ui.streamlit_app.pages import pipeline as pipeline_mod

        src = inspect.getsource(pipeline_mod.render_steps_tab)
        assert "pipeline_run_visualize" not in src


# --------------------------------------------------------------------------- #
# H17c — the persisted scene filter changes which scenes are built
# --------------------------------------------------------------------------- #
@pytest.mark.unit
class TestSceneFilterAffectsFileInfos:
    @staticmethod
    def _df() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "scene_path": ["/data/a.nd2", "/data/b.nd2", "/data/c.nd2"],
                "scene": ["S1", "S2", "S3"],
            }
        )

    def test_empty_selection_processes_all_scenes(self) -> None:
        from bfs2.ui.streamlit_app.pages.pipeline import _build_file_infos

        params = {"input_mode": "CSV File of Paths", "pipeline_selected_scenes": ""}
        infos = _build_file_infos(params, self._df())
        assert [i["stem"] for i in infos] == ["a", "b", "c"]

    def test_single_scene_selection_filters(self) -> None:
        from bfs2.ui.streamlit_app.pages.pipeline import _build_file_infos

        params = {"input_mode": "CSV File of Paths", "pipeline_selected_scenes": "S2"}
        infos = _build_file_infos(params, self._df())
        assert [i["stem"] for i in infos] == ["b"]

    def test_multi_scene_selection_filters(self) -> None:
        from bfs2.ui.streamlit_app.pages.pipeline import _build_file_infos

        params = {"input_mode": "CSV File of Paths", "pipeline_selected_scenes": "S1,S3"}
        infos = _build_file_infos(params, self._df())
        assert [i["stem"] for i in infos] == ["a", "c"]

    def test_numeric_scene_column_matches_string_token(self) -> None:
        from bfs2.ui.streamlit_app.pages.pipeline import _build_file_infos

        df = pd.DataFrame({"path": ["/x/0.tif", "/x/1.tif"], "position": [0, 1]})
        params = {"input_mode": "CSV File of Paths", "pipeline_selected_scenes": "1"}
        infos = _build_file_infos(params, df)
        assert [i["stem"] for i in infos] == ["1"]

    def test_scene_path_column_not_mistaken_for_scene_column(self) -> None:
        # Regression: 'scene_path' contains "scene" but is the file-path column.
        from bfs2.ui.streamlit_app.pages.pipeline import _detect_scene_column

        df = pd.DataFrame({"scene_path": ["/a.nd2"], "scene": ["S1"]})
        assert _detect_scene_column(df) == "scene"

    def test_no_scene_column_is_noop(self) -> None:
        from bfs2.ui.streamlit_app.pages.pipeline import _build_file_infos

        df = pd.DataFrame({"path": ["/a.nd2", "/b.nd2"]})
        params = {"input_mode": "CSV File of Paths", "pipeline_selected_scenes": "S1"}
        infos = _build_file_infos(params, df)
        # No scene column -> filter can't apply -> all rows kept.
        assert [i["stem"] for i in infos] == ["a", "b"]

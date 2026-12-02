"""Tests for project-root / file-list auto-sync in params.py."""

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest


@pytest.mark.unit
class TestEnsureProjectDirSynced:
    """Tests for ensure_project_dir_synced helper."""

    def test_creates_configs_and_csv_with_project_root(self, tmp_path):
        """Helper should create configs dir and CSV with matching project_root row."""
        from bfs2.ui.streamlit_app.params import ensure_project_dir_synced

        project_root = tmp_path / "new_project"
        csv_path = ensure_project_dir_synced(project_root)

        assert csv_path == project_root / "configs" / "processing_parameters.csv"
        assert csv_path.exists()
        df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])
        value = df.loc[df["Parameter"] == "project_root", "Value"].iloc[0]
        assert value == str(project_root)

    def test_updates_stale_project_root_row(self, tmp_path):
        """Helper must overwrite a stale project_root row (the scenario that caused the bug)."""
        from bfs2.ui.streamlit_app.params import (
            ensure_default_params,
            ensure_project_dir_synced,
            update_params_in_csv,
        )

        project_root = tmp_path / "proj_B"
        configs = project_root / "configs"
        configs.mkdir(parents=True)
        csv_path = configs / "processing_parameters.csv"
        ensure_default_params(csv_path)
        update_params_in_csv(csv_path, {"project_root": str(tmp_path / "proj_A")}, stage_hint="io")

        ensure_project_dir_synced(project_root)

        df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])
        value = df.loc[df["Parameter"] == "project_root", "Value"].iloc[0]
        assert value == str(project_root)

    def test_writes_file_list_csv_when_provided(self, tmp_path):
        """Helper should persist file_list_csv path when supplied."""
        from bfs2.ui.streamlit_app.params import ensure_project_dir_synced

        project_root = tmp_path / "proj"
        file_list = tmp_path / "proj" / "paths_csv" / "file_list_123.csv"

        csv_path = ensure_project_dir_synced(project_root, file_list_csv=file_list)

        df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])
        value = df.loc[df["Parameter"] == "file_list_csv", "Value"].iloc[0]
        assert value == str(file_list)

    def test_omitting_file_list_csv_does_not_clear_existing(self, tmp_path):
        """Calling without file_list_csv must not wipe a previously-set row."""
        from bfs2.ui.streamlit_app.params import ensure_project_dir_synced

        project_root = tmp_path / "proj"
        file_list = project_root / "paths_csv" / "file_list_abc.csv"
        ensure_project_dir_synced(project_root, file_list_csv=file_list)

        ensure_project_dir_synced(project_root)

        csv_path = project_root / "configs" / "processing_parameters.csv"
        df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])
        value = df.loc[df["Parameter"] == "file_list_csv", "Value"].iloc[0]
        assert value == str(file_list)


@pytest.mark.unit
class TestInitParamsNoRevert:
    """Regression: init_params() must not revert project_root to a stale CSV value."""

    def test_init_params_does_not_revert_on_stale_csv_project_root(self, tmp_path):
        """If the CSV at the current project contains a stale project_root row
        pointing elsewhere, init_params() must leave session_state['project_root']
        alone — the sidebar widget is authoritative.
        """
        from bfs2.ui.streamlit_app.params import (
            ensure_default_params,
            update_params_in_csv,
        )

        proj_b = tmp_path / "proj_B"
        proj_a = tmp_path / "proj_A"
        configs_b = proj_b / "configs"
        configs_b.mkdir(parents=True)
        csv_b = configs_b / "processing_parameters.csv"
        ensure_default_params(csv_b)
        # Plant a stale project_root pointing at A
        update_params_in_csv(csv_b, {"project_root": str(proj_a)}, stage_hint="io")
        # Also create A's CSV so the old auto-follow would have successfully reverted
        (proj_a / "configs").mkdir(parents=True)
        ensure_default_params(proj_a / "configs" / "processing_parameters.csv")

        session_state: dict = {"project_root": str(proj_b)}
        with patch("bfs2.ui.streamlit_app.params.st") as mock_st:
            mock_st.session_state = session_state
            from bfs2.ui.streamlit_app.params import init_params

            init_params()

        assert session_state["project_root"] == str(proj_b)
        assert Path(session_state["params_csv_path"]) == csv_b
        assert session_state["params_project_root"] == str(proj_b)


@pytest.mark.unit
class TestSidebarChangeAutoSync:
    """The sidebar change handler should auto-sync the new project's CSV
    without requiring a 'Create Project Dir' click."""

    def test_ensure_project_dir_synced_fixes_stale_csv_before_init_params(self, tmp_path):
        """End-to-end simulation of the bug scenario:
        - proj_B has CSV with stale project_root=proj_A
        - user 'switches' to proj_B (call ensure_project_dir_synced first, then init_params)
        - after the sequence, session state + CSV both point to proj_B
        """
        from bfs2.ui.streamlit_app.params import (
            ensure_default_params,
            ensure_project_dir_synced,
            update_params_in_csv,
        )

        proj_a = tmp_path / "proj_A"
        proj_b = tmp_path / "proj_B"
        (proj_a / "configs").mkdir(parents=True)
        ensure_default_params(proj_a / "configs" / "processing_parameters.csv")
        (proj_b / "configs").mkdir(parents=True)
        csv_b = proj_b / "configs" / "processing_parameters.csv"
        ensure_default_params(csv_b)
        update_params_in_csv(csv_b, {"project_root": str(proj_a)}, stage_hint="io")

        # Simulate sidebar handler: mirrors app.py render_sidebar() logic
        ensure_project_dir_synced(proj_b, file_list_csv=None)

        session_state: dict = {"project_root": str(proj_b)}
        with patch("bfs2.ui.streamlit_app.params.st") as mock_st:
            mock_st.session_state = session_state
            from bfs2.ui.streamlit_app.params import init_params

            init_params()

        assert session_state["project_root"] == str(proj_b)
        df = pd.read_csv(csv_b, keep_default_na=False, na_values=[""])
        value = df.loc[df["Parameter"] == "project_root", "Value"].iloc[0]
        assert value == str(proj_b)


@pytest.mark.unit
class TestEnsureProjectDirSyncedIsCalled:
    """Unit-check that the sidebar / Save CSV wiring exists at the source level."""

    def test_sidebar_handler_imports_ensure_project_dir_synced(self):
        src = (Path(__file__).resolve().parents[1] / "bfs2/ui/streamlit_app/app.py").read_text(encoding="utf-8")
        assert "ensure_project_dir_synced" in src

    def test_browse_select_this_calls_ensure_project_dir_synced(self):
        """The Browse Directory 'Select This' flow must also run the helper,
        otherwise selecting a project folder bypasses the stale-CSV protection.
        """
        root = Path(__file__).resolve().parents[1] / "bfs2/ui/streamlit_app"
        src = (root / "app.py").read_text(encoding="utf-8")
        switch = (root / "project_switch.py").read_text(encoding="utf-8")
        # Both project-root change paths (typed input + Browse "Select This") open the
        # project through open_project, which runs the helper; Create Project Dir calls it too.
        assert src.count("open_project(") >= 2 and src.count("ensure_project_dir_synced(") >= 1
        assert "ensure_project_dir_synced(" in switch

    def test_load_data_save_csv_imports_ensure_project_dir_synced(self):
        src = (Path(__file__).resolve().parents[1] / "bfs2/ui/streamlit_app/pages/load_data.py").read_text(
            encoding="utf-8"
        )
        # Both Save CSV handlers should wire the helper in.
        assert src.count("ensure_project_dir_synced(project_root, file_list_csv=csv_path)") >= 2


@pytest.mark.unit
class TestInitParamsMockSessionState:
    """Control test: init_params still populates params dict and cache keys."""

    def test_init_params_sets_cache_keys(self, tmp_path):
        from bfs2.ui.streamlit_app.params import ensure_default_params

        project_root = tmp_path / "proj"
        (project_root / "configs").mkdir(parents=True)
        csv_path = project_root / "configs" / "processing_parameters.csv"
        ensure_default_params(csv_path)

        session_state: dict = {"project_root": str(project_root)}
        with patch("bfs2.ui.streamlit_app.params.st") as mock_st:
            mock_st.session_state = session_state
            from bfs2.ui.streamlit_app.params import init_params

            result = init_params()

        assert isinstance(result, dict)
        assert session_state["params"] is result
        assert Path(session_state["params_csv_path"]) == csv_path
        assert session_state["params_project_root"] == str(project_root)
        assert session_state["_params_widget_reload_required"] is True


@pytest.mark.unit
def test_init_params_heals_a_legacy_zarr_format_label(tmp_path):
    """A copied CSV carrying ``post_zarr_format,v3`` reached the widget unmatched and ran as v2."""
    from bfs2.ui.streamlit_app.params import ensure_default_params, update_params_in_csv

    proj = tmp_path / "proj"
    (proj / "configs").mkdir(parents=True)
    csv_path = proj / "configs" / "processing_parameters.csv"
    ensure_default_params(csv_path)
    update_params_in_csv(csv_path, {"post_zarr_format": "v3"}, stage_hint="postprocessing")

    session_state: dict = {"project_root": str(proj)}
    with patch("bfs2.ui.streamlit_app.params.st") as mock_st:
        mock_st.session_state = session_state
        from bfs2.ui.streamlit_app.params import init_params

        params = init_params()

    assert params["post_zarr_format"] == "3"
    df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])
    assert df.loc[df["Parameter"] == "post_zarr_format", "Value"].iloc[0] == "3"


@pytest.mark.unit
def test_init_params_still_loads_when_migration_fails(tmp_path, monkeypatch):
    from bfs2.ui.streamlit_app import params as params_mod
    from bfs2.ui.streamlit_app.params import ensure_default_params

    proj = tmp_path / "proj"
    (proj / "configs").mkdir(parents=True)
    ensure_default_params(proj / "configs" / "processing_parameters.csv")

    def _boom(_path):
        raise OSError("csv locked by another writer")

    monkeypatch.setattr(params_mod, "migrate_params_csv", _boom)
    session_state: dict = {"project_root": str(proj)}
    with patch("bfs2.ui.streamlit_app.params.st") as mock_st:
        mock_st.session_state = session_state
        params = params_mod.init_params()
    assert "post_zarr_format" in params and len(params) > 100, "the unmigrated CSV must still load"

"""Tests for the CSV-reload-doesn't-overwrite-edits guard.

Regression coverage for a bug where the bound-widget pattern in state_manager
(`del st.session_state[key] + value=current`) caused Streamlit to display the
OLD widget cache value after a CSV reload, fire on_change with the OLD value,
and overwrite the user's just-loaded CSV — destroying the edit.

Two layers of defense are tested:
  1. ``_widget_callbacks_paused`` flag — set by reload helpers, checked by the
     ``_make_on_change`` callback to skip writes during the post-reload render.
  2. Bound-widget pattern in StateManager — values flow CSV -> session_state[key]
     -> widget, so on_change fires only on real user input.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest


class _FakeSessionState(dict):
    """Minimal stand-in for streamlit's SessionStateProxy.

    Supports both attribute and item access, enough for the code paths under
    test. Streamlit's real SessionStateProxy does the same.
    """

    def __getattr__(self, name: str):  # noqa: D401
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value) -> None:
        self[name] = value


@pytest.mark.unit
class TestMakeOnChangePauseFlag:
    """``_make_on_change`` callback respects the pause flag."""

    def test_callback_skips_when_pause_flag_set(self):
        """on_change must no-op when _widget_callbacks_paused is True."""
        from bfs2.ui.streamlit_app import state_manager

        fake_state = _FakeSessionState({"lf_lf_ch0_out_min": 0.0, "_widget_callbacks_paused": True})
        with (
            patch.object(state_manager, "st", MagicMock(session_state=fake_state)),
            patch.object(state_manager, "set_param") as mock_set_param,
        ):
            cb = state_manager._make_on_change("lf_ch0_out_min", "lf_lf_ch0_out_min")
            cb()
        mock_set_param.assert_not_called()

    def test_callback_writes_when_pause_flag_false(self):
        """on_change must write to CSV when the pause flag is unset/False."""
        from bfs2.ui.streamlit_app import state_manager

        fake_state = _FakeSessionState({"lf_lf_ch0_out_min": 0.5, "_widget_callbacks_paused": False})
        with (
            patch.object(state_manager, "st", MagicMock(session_state=fake_state)),
            patch.object(state_manager, "set_param") as mock_set_param,
        ):
            cb = state_manager._make_on_change("lf_ch0_out_min", "lf_lf_ch0_out_min")
            cb()
        mock_set_param.assert_called_once_with("lf_ch0_out_min", "0.5", save=True)

    def test_callback_writes_when_pause_flag_absent(self):
        """on_change must write when the flag has never been set."""
        from bfs2.ui.streamlit_app import state_manager

        fake_state = _FakeSessionState({"my_key": "hello"})
        with (
            patch.object(state_manager, "st", MagicMock(session_state=fake_state)),
            patch.object(state_manager, "set_param") as mock_set_param,
        ):
            cb = state_manager._make_on_change("my_csv_param", "my_key")
            cb()
        mock_set_param.assert_called_once_with("my_csv_param", "hello", save=True)


@pytest.mark.unit
class TestReloadHelpersSetPauseFlag:
    """Each helper that updates st.session_state["params"] must also set the pause flag."""

    def test_load_params_csv_simple_sets_flag(self, tmp_path: Path):
        from bfs2.ui.streamlit_app import params as params_module

        csv_path = tmp_path / "p.csv"
        pd.DataFrame(
            [
                {"Parameter": "lf_ch0_out_min", "Value": "0.5", "Stage": "preprocessing", "Description": ""},
            ]
        ).to_csv(csv_path, index=False)

        fake_state: dict = _FakeSessionState()
        with patch.object(params_module, "st", MagicMock(session_state=fake_state)):
            params_module.load_params_csv_simple(csv_path)

        assert fake_state["_widget_callbacks_paused"] is True
        assert fake_state["_params_widget_reload_required"] is True
        assert fake_state["params"]["lf_ch0_out_min"] == "0.5"

    def test_reload_params_from_csv_sets_flag(self, tmp_path: Path):
        from bfs2.ui.streamlit_app import params as params_module

        csv_path = tmp_path / "configs" / "processing_parameters.csv"
        csv_path.parent.mkdir()
        pd.DataFrame(
            [
                {"Parameter": "lf_ch1_out_max", "Value": "2.5", "Stage": "preprocessing", "Description": ""},
            ]
        ).to_csv(csv_path, index=False)

        fake_state = _FakeSessionState({"project_root": str(tmp_path)})
        with patch.object(params_module, "st", MagicMock(session_state=fake_state)):
            params_module.reload_params_from_csv()

        assert fake_state["_widget_callbacks_paused"] is True
        assert fake_state["params"]["lf_ch1_out_max"] == "2.5"

    def test_init_params_sets_flag(self, tmp_path: Path):
        from bfs2.ui.streamlit_app import params as params_module

        fake_state = _FakeSessionState({"project_root": str(tmp_path)})
        with patch.object(params_module, "st", MagicMock(session_state=fake_state)):
            params_module.init_params()

        assert fake_state["_widget_callbacks_paused"] is True
        assert "params" in fake_state


@pytest.mark.unit
class TestRoundTripDataFlow:
    """Full data flow: external CSV edit -> reload -> params dict reflects new values."""

    def test_external_edit_propagates_through_load_params_csv_simple(self, tmp_path: Path):
        """The exact user scenario: edit CSV externally, reload via the helper,
        confirm the dict reflects the new values."""
        from bfs2.config.params_io import load_params_csv as raw_load
        from bfs2.ui.streamlit_app import params as params_module

        csv_path = tmp_path / "processing_parameters.csv"
        pd.DataFrame(
            [
                {"Parameter": "lf_ch0_out_min", "Value": "0.0", "Stage": "preprocessing", "Description": ""},
                {"Parameter": "lf_ch0_out_max", "Value": "1.0", "Stage": "preprocessing", "Description": ""},
            ]
        ).to_csv(csv_path, index=False)

        # Sanity check: starting state
        assert raw_load(csv_path)["lf_ch0_out_min"] == "0.0"

        # User edits externally (as if in Excel)
        # dtype=str keeps "Value" as object. Without it pandas infers float64
        # from the all-numeric column, and assigning a str into a float64 column
        # is a TypeError on pandas 3 (it was a FutureWarning on 2.x). A params
        # CSV is text end to end -- the loader hands back strings -- so reading
        # it as text is also the faithful simulation of an external edit.
        df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""], dtype=str)
        df.loc[df["Parameter"] == "lf_ch0_out_min", "Value"] = "0.5"
        df.loc[df["Parameter"] == "lf_ch0_out_max", "Value"] = "2.5"
        df.to_csv(csv_path, index=False)

        # User reloads in streamlit
        fake_state = _FakeSessionState()
        with patch.object(params_module, "st", MagicMock(session_state=fake_state)):
            reloaded = params_module.load_params_csv_simple(csv_path)

        assert reloaded["lf_ch0_out_min"] == "0.5"
        assert reloaded["lf_ch0_out_max"] == "2.5"
        assert fake_state["params"]["lf_ch0_out_min"] == "0.5"
        assert fake_state["params"]["lf_ch0_out_max"] == "2.5"

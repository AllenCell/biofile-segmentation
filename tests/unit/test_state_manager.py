"""Unit tests for the BFS2 StateManager module.

Tests the centralized state management system that replaces
the double-bind widget anti-pattern with proper key= + on_change callbacks.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


@pytest.mark.unit
class TestMakeOnChange:
    """Test the _make_on_change callback factory."""

    @patch("bfs2.ui.streamlit_app.state_manager.set_param")
    @patch("bfs2.ui.streamlit_app.state_manager.st")
    def test_callback_reads_widget_key_and_writes_csv(self, mock_st, mock_set_param):
        """Callback should read from session_state[widget_key] and call set_param."""
        from bfs2.ui.streamlit_app.state_manager import _make_on_change

        mock_st.session_state = {"my_widget": 42}
        callback = _make_on_change("my_param", "my_widget")
        callback()
        mock_set_param.assert_called_once_with("my_param", "42", save=True)

    @patch("bfs2.ui.streamlit_app.state_manager.set_param")
    @patch("bfs2.ui.streamlit_app.state_manager.st")
    def test_callback_bool_serialization(self, mock_st, mock_set_param):
        """Boolean values should be serialized as lowercase strings."""
        from bfs2.ui.streamlit_app.state_manager import _make_on_change

        mock_st.session_state = {"my_cb": True}
        callback = _make_on_change("my_param", "my_cb")
        callback()
        mock_set_param.assert_called_once_with("my_param", "true", save=True)

    @patch("bfs2.ui.streamlit_app.state_manager.set_param")
    @patch("bfs2.ui.streamlit_app.state_manager.st")
    def test_callback_list_serialization(self, mock_st, mock_set_param):
        """List values should be serialized as comma-separated strings."""
        from bfs2.ui.streamlit_app.state_manager import _make_on_change

        mock_st.session_state = {"my_multi": [1, 2, 3]}
        callback = _make_on_change("my_param", "my_multi")
        callback()
        mock_set_param.assert_called_once_with("my_param", "1,2,3", save=True)

    @patch("bfs2.ui.streamlit_app.state_manager.set_param")
    @patch("bfs2.ui.streamlit_app.state_manager.st")
    def test_callback_none_serialization(self, mock_st, mock_set_param):
        """None values should be serialized as empty strings."""
        from bfs2.ui.streamlit_app.state_manager import _make_on_change

        mock_st.session_state = {"my_widget": None}
        callback = _make_on_change("my_param", "my_widget")
        callback()
        mock_set_param.assert_called_once_with("my_param", "", save=True)

    @patch("bfs2.ui.streamlit_app.state_manager.set_param")
    @patch("bfs2.ui.streamlit_app.state_manager.st")
    def test_callback_default_widget_key_matches_param(self, mock_st, mock_set_param):
        """When widget_key is None, it should default to param_name."""
        from bfs2.ui.streamlit_app.state_manager import _make_on_change

        mock_st.session_state = {"threshold": 0.5}
        callback = _make_on_change("threshold")
        callback()
        mock_set_param.assert_called_once_with("threshold", "0.5", save=True)


@pytest.mark.unit
class TestEnsureSessionKey:
    """Test the _ensure_session_key helper."""

    @patch("bfs2.ui.streamlit_app.state_manager.st")
    def test_sets_key_when_absent(self, mock_st):
        """Should set session_state[key] when key is not present."""
        from bfs2.ui.streamlit_app.state_manager import _ensure_session_key

        mock_st.session_state = {}
        _ensure_session_key("new_key", 42)
        assert mock_st.session_state["new_key"] == 42

    @patch("bfs2.ui.streamlit_app.state_manager.st")
    def test_does_not_overwrite_existing(self, mock_st):
        """Should NOT overwrite an existing session_state value."""
        from bfs2.ui.streamlit_app.state_manager import _ensure_session_key

        mock_st.session_state = {"existing_key": "user_value"}
        _ensure_session_key("existing_key", "default_value")
        assert mock_st.session_state["existing_key"] == "user_value"


@pytest.mark.unit
class TestStateManagerInitializeKey:
    """Test StateManager.initialize_key method."""

    @patch("bfs2.ui.streamlit_app.state_manager.get_params")
    @patch("bfs2.ui.streamlit_app.state_manager.get_param")
    @patch("bfs2.ui.streamlit_app.state_manager.st")
    def test_loads_from_csv_when_key_absent(self, mock_st, mock_get_param, mock_get_params):
        """Should load value from CSV params when key is not in session_state."""
        from bfs2.ui.streamlit_app.state_manager import StateManager

        mock_st.session_state = {}
        mock_get_params.return_value = {"threshold": "0.7"}
        mock_get_param.return_value = 0.7

        mgr = StateManager()
        mgr.initialize_key("threshold", 0.4)

        assert mock_st.session_state["threshold"] == 0.7

    @patch("bfs2.ui.streamlit_app.state_manager.get_params")
    @patch("bfs2.ui.streamlit_app.state_manager.get_param")
    @patch("bfs2.ui.streamlit_app.state_manager.st")
    def test_keeps_value_when_csv_matches(self, mock_st, mock_get_param, mock_get_params):
        """Should keep existing value when CSV value matches session_state."""
        from bfs2.ui.streamlit_app.state_manager import StateManager

        mock_st.session_state = {"threshold": 0.9}
        mock_get_params.return_value = {"threshold": "0.9"}
        mock_get_param.return_value = 0.9

        mgr = StateManager()
        mgr.initialize_key("threshold", 0.4)

        assert mock_st.session_state["threshold"] == 0.9

    @patch("bfs2.ui.streamlit_app.state_manager.get_params")
    @patch("bfs2.ui.streamlit_app.state_manager.get_param")
    @patch("bfs2.ui.streamlit_app.state_manager.st")
    def test_validates_against_valid_values(self, mock_st, mock_get_param, mock_get_params):
        """Should fall back to default if loaded value not in valid_values."""
        from bfs2.ui.streamlit_app.state_manager import StateManager

        mock_st.session_state = {}
        mock_get_params.return_value = {"model": "invalid_model"}
        mock_get_param.return_value = "invalid_model"

        mgr = StateManager()
        mgr.initialize_key("model", "nuclei", valid_values=["nuclei", "cyto3"])

        assert mock_st.session_state["model"] == "nuclei"

    @patch("bfs2.ui.streamlit_app.state_manager.get_params")
    @patch("bfs2.ui.streamlit_app.state_manager.get_param")
    @patch("bfs2.ui.streamlit_app.state_manager.st")
    def test_type_tolerant_valid_values(self, mock_st, mock_get_param, mock_get_params):
        """int loaded from CSV should match string options via type-tolerant comparison."""
        from bfs2.ui.streamlit_app.state_manager import StateManager

        mock_st.session_state = {}
        mock_get_params.return_value = {"scene": "2"}
        mock_get_param.return_value = 2  # get_param returns int when default is int

        mgr = StateManager()
        mgr.initialize_key("scene", "1", valid_values=["1", "2", "3"])

        # Should match "2" (string) via type-tolerant comparison, not fall back to "1"
        assert mock_st.session_state["scene"] == "2"

    @patch("bfs2.ui.streamlit_app.state_manager.get_params")
    @patch("bfs2.ui.streamlit_app.state_manager.get_param")
    @patch("bfs2.ui.streamlit_app.state_manager.st")
    def test_uses_param_name_override(self, mock_st, mock_get_param, mock_get_params):
        """Should use param_name for CSV lookup when different from key."""
        from bfs2.ui.streamlit_app.state_manager import StateManager

        mock_st.session_state = {}
        mock_get_params.return_value = {"csv_param": "csv_value"}
        mock_get_param.return_value = "csv_value"

        mgr = StateManager()
        mgr.initialize_key("widget_key", "default", param_name="csv_param")

        mock_get_param.assert_called_once_with(mock_get_params.return_value, "csv_param", "default")
        assert mock_st.session_state["widget_key"] == "csv_value"


@pytest.mark.unit
class TestFindMatchingOption:
    """Test the _find_matching_option type-tolerant comparison."""

    def test_exact_match(self):
        from bfs2.ui.streamlit_app.state_manager import _find_matching_option

        assert _find_matching_option("nuclei", ["nuclei", "cyto3"]) == "nuclei"

    def test_int_vs_string_options(self):
        """int 2 should match string '2' in options list."""
        from bfs2.ui.streamlit_app.state_manager import _find_matching_option

        result = _find_matching_option(2, ["1", "2", "3"])
        assert result == "2"
        assert isinstance(result, str)

    def test_string_vs_int_options(self):
        """string '2' should match int 2 in options list."""
        from bfs2.ui.streamlit_app.state_manager import _find_matching_option

        result = _find_matching_option("2", [1, 2, 3])
        assert result == 2
        assert isinstance(result, int)

    def test_float_vs_string_options(self):
        """float 0.4 should match string '0.4' in options list."""
        from bfs2.ui.streamlit_app.state_manager import _find_matching_option

        result = _find_matching_option(0.4, ["0.4", "0.5", "0.6"])
        assert result == "0.4"
        assert isinstance(result, str)

    def test_no_match_returns_none(self):
        from bfs2.ui.streamlit_app.state_manager import _find_matching_option

        assert _find_matching_option("invalid", ["nuclei", "cyto3"]) is None

    def test_bool_vs_string(self):
        """bool True should match string 'True' in options list."""
        from bfs2.ui.streamlit_app.state_manager import _find_matching_option

        result = _find_matching_option(True, ["True", "False"])
        assert result == "True"

    def test_whitespace_tolerance(self):
        from bfs2.ui.streamlit_app.state_manager import _find_matching_option

        assert _find_matching_option(" nuclei ", ["nuclei", "cyto3"]) == "nuclei"


@pytest.mark.unit
class TestStateManagerGet:
    """Test StateManager.get method."""

    @patch("bfs2.ui.streamlit_app.state_manager.st")
    def test_returns_session_state_value(self, mock_st):
        from bfs2.ui.streamlit_app.state_manager import StateManager

        mock_st.session_state = {"key": "value"}
        mgr = StateManager()
        assert mgr.get("key") == "value"

    @patch("bfs2.ui.streamlit_app.state_manager.st")
    def test_returns_default_when_missing(self, mock_st):
        from bfs2.ui.streamlit_app.state_manager import StateManager

        mock_st.session_state = {}
        mgr = StateManager()
        assert mgr.get("missing", "fallback") == "fallback"


@pytest.mark.unit
class TestCoerceNumberArgs:
    """Guard against StreamlitMixedNumericTypesError by ensuring all numeric
    widget args share a single type before they hit st.number_input/st.slider.
    """

    def test_all_int_stays_int(self):
        from bfs2.ui.streamlit_app.state_manager import _coerce_number_args

        value, lo, hi, step = _coerce_number_args(5, 0, 10, 1)
        assert (value, lo, hi, step) == (5, 0, 10, 1)
        assert all(isinstance(v, int) for v in (value, lo, hi, step))

    def test_int_value_with_float_bounds_promotes_to_float(self):
        """This is the exact crash from the field report: int value + float bounds."""
        from bfs2.ui.streamlit_app.state_manager import _coerce_number_args

        value, lo, hi, step = _coerce_number_args(181, 10.0, 1000.0, 1.0)
        assert (value, lo, hi, step) == (181.0, 10.0, 1000.0, 1.0)
        assert all(isinstance(v, float) for v in (value, lo, hi, step))

    def test_float_value_with_int_bounds_promotes_to_float(self):
        from bfs2.ui.streamlit_app.state_manager import _coerce_number_args

        value, lo, hi, step = _coerce_number_args(0.5, 0, 1, 1)
        assert all(isinstance(v, float) for v in (value, lo, hi, step))

    def test_none_values_preserved(self):
        from bfs2.ui.streamlit_app.state_manager import _coerce_number_args

        value, lo, hi, step = _coerce_number_args(5, None, None, None)
        assert value == 5
        assert lo is None
        assert hi is None
        assert step is None

    def test_bool_value_not_coerced(self):
        """Booleans are a subclass of int in Python; don't silently cast them."""
        from bfs2.ui.streamlit_app.state_manager import _coerce_number_args

        value, lo, hi, step = _coerce_number_args(True, None, None, None)
        assert value is True

    def test_all_none_is_noop(self):
        from bfs2.ui.streamlit_app.state_manager import _coerce_number_args

        assert _coerce_number_args(None, None, None, None) == (None, None, None, None)

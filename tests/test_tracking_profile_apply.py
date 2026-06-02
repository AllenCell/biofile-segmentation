"""Tests for apply_tracking_profile (Streamlit tracking-page preset helper).

Covers the lightweight "Apply Preset Only" path: stamping a TRACKING_PROFILES
entry's static settings into the CSV + session_state without running mask
analysis. The helper is the seam between the UI button click and both
``set_param(save=True)`` (CSV persistence) and ``st.session_state`` (widget
refresh on the next render).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


class _FakeSessionState(dict):
    """Minimal stand-in for st.session_state used by the helper."""

    def __getattr__(self, name):
        """Allow attribute-style read access mirroring streamlit's SessionStateProxy."""
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        """Allow attribute-style writes; mirrors streamlit's SessionStateProxy."""
        self[name] = value


@pytest.mark.unit
class TestApplyTrackingProfile:
    """Verify apply_tracking_profile's CSV + session-state side effects per profile."""

    def _patches(self, fake_state):
        """Return the (st, set_param) patches needed to isolate the helper."""
        from bfs2.ui.streamlit_app.pages import track

        return (
            patch.object(track, "st", MagicMock(session_state=fake_state)),
            patch.object(track, "set_param"),
        )

    def test_lattice_profile_writes_csv_and_session_state(self):
        """Applying 'lattice' must persist every setting via set_param and mirror to session_state."""
        from bfs2.tracking.auto_tuner import TRACKING_PROFILES
        from bfs2.ui.streamlit_app.pages import track

        fake_state = _FakeSessionState()
        expected = TRACKING_PROFILES["lattice"]["settings"]

        st_patch, set_param_patch = self._patches(fake_state)
        with st_patch, set_param_patch as mock_set_param:
            applied = track.apply_tracking_profile("lattice")

        assert applied == dict(expected)
        for name, value in expected.items():
            mock_set_param.assert_any_call(name, value, save=True)
            assert fake_state[name] == value
        assert mock_set_param.call_count == len(expected)

    def test_spinning_disk_profile_writes_csv_and_session_state(self):
        """Applying 'spinning_disk' must persist every setting via set_param and mirror to session_state."""
        from bfs2.tracking.auto_tuner import TRACKING_PROFILES
        from bfs2.ui.streamlit_app.pages import track

        fake_state = _FakeSessionState()
        expected = TRACKING_PROFILES["spinning_disk"]["settings"]

        st_patch, set_param_patch = self._patches(fake_state)
        with st_patch, set_param_patch as mock_set_param:
            applied = track.apply_tracking_profile("spinning_disk")

        assert applied == dict(expected)
        for name, value in expected.items():
            mock_set_param.assert_any_call(name, value, save=True)
            assert fake_state[name] == value
        assert mock_set_param.call_count == len(expected)

    def test_auto_profile_is_noop(self):
        """The 'auto' profile has empty settings — applying it should write nothing."""
        from bfs2.ui.streamlit_app.pages import track

        fake_state = _FakeSessionState()
        st_patch, set_param_patch = self._patches(fake_state)
        with st_patch, set_param_patch as mock_set_param:
            applied = track.apply_tracking_profile("auto")

        assert applied == {}
        mock_set_param.assert_not_called()
        assert dict(fake_state) == {}

    def test_unknown_profile_raises_keyerror(self):
        """Unknown profile names must raise KeyError without touching CSV or session_state."""
        from bfs2.ui.streamlit_app.pages import track

        fake_state = _FakeSessionState()
        st_patch, set_param_patch = self._patches(fake_state)
        with st_patch, set_param_patch as mock_set_param:
            with pytest.raises(KeyError, match="Unknown tracking profile"):
                track.apply_tracking_profile("does_not_exist")

        mock_set_param.assert_not_called()
        assert dict(fake_state) == {}

    def test_underscore_prefixed_keys_skipped(self):
        """Internal "_*" keys in a profile's settings dict must not leak into CSV."""
        from bfs2.ui.streamlit_app.pages import track

        fake_state = _FakeSessionState()
        fake_profiles = {
            "test_profile": {
                "description": "test",
                "settings": {
                    "track_max_jump_factor": 1.5,
                    "_internal": "ignored",
                },
            },
        }
        st_patch, set_param_patch = self._patches(fake_state)
        with (
            st_patch,
            set_param_patch as mock_set_param,
            patch("bfs2.tracking.auto_tuner.TRACKING_PROFILES", fake_profiles),
        ):
            applied = track.apply_tracking_profile("test_profile")

        assert applied == {"track_max_jump_factor": 1.5}
        mock_set_param.assert_called_once_with("track_max_jump_factor", 1.5, save=True)
        assert "_internal" not in fake_state

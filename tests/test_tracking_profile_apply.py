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
        # ...and the project records which profile it now carries, so the Dataset
        # section's auto-detection never layers a second profile on top of it.
        mock_set_param.assert_any_call("track_profile", "lattice", save=True)
        assert mock_set_param.call_count == len(expected) + 1

    def test_switching_from_mouse_organoid_to_the_mitotic_profile_turns_its_corrections_off(self):
        """The mitotic-correction preset names the two corrections it does not use, so a project that
        had mouse_organoid applied does not keep them on."""
        from bfs2.ui.streamlit_app.pages import track

        fake_state = _FakeSessionState()
        st_patch, set_param_patch = self._patches(fake_state)
        with st_patch, set_param_patch:
            track.apply_tracking_profile("mouse_organoid")
            assert fake_state["track_mitotic_resplit"] is True and fake_state["track_fragment_rejoin"] is True
            track.apply_tracking_profile("mouse_organoid_mitotic")
        assert fake_state["track_mitotic_resplit"] is False and fake_state["track_fragment_rejoin"] is False
        assert "_validated" not in fake_state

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
        # ...and the project records which profile it now carries, so the Dataset
        # section's auto-detection never layers a second profile on top of it.
        mock_set_param.assert_any_call("track_profile", "spinning_disk", save=True)
        assert mock_set_param.call_count == len(expected) + 1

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
        mock_set_param.assert_any_call("track_max_jump_factor", 1.5, save=True)
        mock_set_param.assert_any_call("track_profile", "test_profile", save=True)
        assert all(c.args[0] != "_internal" for c in mock_set_param.call_args_list)
        assert "_internal" not in fake_state


LATTICE_META = {"Microscope": "Lattice Lightsheet"}


def _registry_params(**rows):
    from bfs2.config._default_params import DEFAULT_PARAMS

    params = {row["Parameter"]: row["Value"] for row in DEFAULT_PARAMS}
    params.update(rows)
    return params


@pytest.mark.unit
class TestDatasetSectionProfile:
    """The Track page applies the detected profile once, says so, and can turn it off."""

    def _run(self, params, metadata, ticked):
        from bfs2.ui.streamlit_app.pages import track

        fake_st = MagicMock(session_state=_FakeSessionState())
        fake_st.checkbox.return_value = ticked
        with (
            patch.object(track, "st", fake_st),
            patch.object(track, "set_param") as set_param,
            patch.object(track, "_cached_profile_metadata", return_value=metadata),
        ):
            track._render_tracking_profile(params)
        return fake_st, {c.args[0]: c.args[1] for c in set_param.call_args_list}

    def test_lattice_data_gets_the_profile_on_first_render_and_is_told(self):
        from bfs2.tracking.auto_tuner import TRACKING_PROFILES

        fake_st, written = self._run(_registry_params(raw="/data/stitched"), LATTICE_META, ticked=True)

        assert written == {**TRACKING_PROFILES["lattice"]["settings"], "track_profile": "lattice"}
        message = fake_st.success.call_args.args[0]
        assert "lattice" in message and "Microscope = 'Lattice Lightsheet'" in message
        fake_st.rerun.assert_not_called()

    def test_unticking_the_profile_restores_the_defaults_and_records_none(self):
        from bfs2.config._default_params import DEFAULT_PARAMS
        from bfs2.tracking.auto_tuner import TRACKING_PROFILES

        registry = {row["Parameter"]: row["Value"] for row in DEFAULT_PARAMS}
        applied = {k: str(v) for k, v in TRACKING_PROFILES["lattice"]["settings"].items()}
        params = _registry_params(raw="/data/stitched", track_profile="lattice", **applied)

        fake_st, written = self._run(params, LATTICE_META, ticked=False)

        assert written["track_profile"] == "none"
        assert {k: written[k] for k in applied} == {k: registry[k] for k in applied}
        fake_st.rerun.assert_called_once()

    def test_other_data_is_left_alone(self):
        fake_st, written = self._run(_registry_params(raw="/data/plate.czi"), {"Microscope": "LSM 980"}, ticked=False)

        assert written == {}
        fake_st.checkbox.assert_not_called()


@pytest.mark.unit
def test_the_bead_switch_is_labelled_as_a_property_of_the_dataset():
    """The control says what the user is telling us -- the sample has beads -- and lives in the
    Dataset section, not among the tracker's corrective passes."""
    import ast
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "bfs2" / "ui" / "streamlit_app" / "pages" / "track.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    found = []
    for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        for call in (n for n in ast.walk(fn) if isinstance(n, ast.Call)):
            args = [a.value if isinstance(a, ast.Constant) else None for a in call.args[:2]]
            if getattr(call.func, "attr", None) == "checkbox" and args[1:] == ["track_bead_filter"]:
                found.append((fn.name, args[0]))
    assert found == [("_render_bead_switch", "This dataset contains fiducial beads (filter them out of tracking)")]

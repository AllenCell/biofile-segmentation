"""Tests for _resolve_preview_channel_seed (image-preview channel persistence).

The image-preview channel checkboxes must not reset to defaults every time the
user switches which image is inspected. The seed resolver keeps the last
selection across images (filtered to the new image's valid channels) and falls
back to fluorescence defaults only when nothing carries over. The configured
nuclei / cell channels seed a new image ahead of both.
"""

from __future__ import annotations

import pytest


@pytest.mark.unit
class TestResolvePreviewChannelSeed:
    """Pure-function tests for _resolve_preview_channel_seed."""

    LABELS = {0: "DAPI", 1: "GFP", 2: "RFP", 3: "BF"}

    def _resolve(self, **kwargs):
        from bfs2.ui.streamlit_app.pages.load_data import _resolve_preview_channel_seed

        defaults = {
            "persisted_selection": None,
            "last_selection": None,
            "channel_options": [0, 1, 2, 3],
            "channel_labels": self.LABELS,
            "num_real_channels": 4,
        }
        defaults.update(kwargs)
        return _resolve_preview_channel_seed(**defaults)

    def test_last_selection_carries_across_images(self):
        """No per-file record → reuse the last selection (this is the bug fix)."""
        assert self._resolve(persisted_selection=None, last_selection=[1]) == [1]

    def test_persisted_selection_preferred_over_last(self):
        """This image's own remembered selection wins over the global last one."""
        assert self._resolve(persisted_selection=[2], last_selection=[1]) == [2]

    def test_stale_channels_filtered_then_fall_back_to_defaults(self):
        """A carried selection with no valid channel for the new image → defaults."""
        # New image only has channels 0,1; last selection referenced channel 5.
        result = self._resolve(
            last_selection=[5],
            channel_options=[0, 1],
            channel_labels={0: "DAPI", 1: "GFP"},
            num_real_channels=2,
        )
        assert result == [0, 1]

    def test_carried_selection_filtered_to_valid_channels(self):
        """Partially-valid carried selection keeps only channels the image has."""
        result = self._resolve(
            last_selection=[1, 5],
            channel_options=[0, 1],
            channel_labels={0: "DAPI", 1: "GFP"},
            num_real_channels=2,
        )
        assert result == [1]

    def test_defaults_skip_brightfield_and_out_of_range(self):
        """Fallback defaults pick fluorescence channels, skipping BF/TL and virtuals."""
        # Channel 3 is BF (skipped); channel 4 would be a label-free virtual
        # (>= num_real_channels, skipped).
        result = self._resolve(
            channel_options=[0, 1, 2, 3, 4],
            channel_labels={0: "DAPI", 1: "GFP", 2: "RFP", 3: "BF", 4: "GFP_nuclei"},
            num_real_channels=4,
        )
        assert result == [0, 1, 2]

    def test_role_channels_beat_fluorescence_fallback(self):
        """Configured nuclei/cell channels are pre-checked instead of every fluorescence channel."""
        assert self._resolve(role_channels=(0, 2)) == [0, 2]

    def test_role_channels_beat_carried_over_last_selection(self):
        """A new image seeds from the nuclei/cell channels, not from the previous image's picks."""
        assert self._resolve(last_selection=[1], role_channels=(0, 2)) == [0, 2]

    def test_persisted_selection_beats_role_channels(self):
        """This image's own manual pick (made under the same roles) still wins."""
        assert self._resolve(persisted_selection=[1], role_channels=(0, 2)) == [1]

    def test_role_channels_missing_from_the_image_fall_through(self):
        """Role channels this image lacks yield to the last selection, then to the defaults."""
        assert self._resolve(last_selection=[1], role_channels=(7,)) == [1]
        assert self._resolve(role_channels=(7,)) == [0, 1, 2]


@pytest.mark.unit
class TestPreviewRoleChannels:
    """Pure-function tests for _preview_role_channels."""

    def _roles(self, params, channel_options=(0, 1, 2, 3), num_real_channels=4):
        from bfs2.ui.streamlit_app.pages.load_data import _preview_role_channels

        return _preview_role_channels(params, list(channel_options), num_real_channels)

    def test_nuclei_then_cell_in_order(self):
        assert self._roles({"nuclei_channel_index": "2", "cyto_channel_index": "0"}) == (2, 0)

    def test_dual_nuclei_secondary_is_included(self):
        params = {"nuclei_channel_index": "0", "nuclei_channel_index_secondary": "1", "cyto_channel_index": "2"}
        assert self._roles(params) == (0, 1, 2)

    def test_unset_and_none_sentinel_are_ignored(self):
        params = {"nuclei_channel_index": "", "nuclei_channel_index_secondary": "-1", "cyto_channel_index": ""}
        assert self._roles(params) == ()
        assert self._roles({}) == ()

    def test_unparseable_value_is_ignored(self):
        assert self._roles({"nuclei_channel_index": "nuclei", "cyto_channel_index": "1"}) == (1,)

    def test_out_of_range_channel_is_dropped(self):
        assert self._roles({"nuclei_channel_index": "9", "cyto_channel_index": "1"}) == (1,)

    def test_label_free_virtual_channel_is_never_a_role(self):
        """A virtual channel sits in channel_options past num_real_channels: checking it runs a prediction."""
        params = {"nuclei_channel_index": "4", "cyto_channel_index": "5"}
        assert self._roles(params, channel_options=(0, 1, 2, 3, 4, 5)) == ()

    def test_channel_used_for_two_roles_appears_once(self):
        assert self._roles({"nuclei_channel_index": "1", "cyto_channel_index": "1"}) == (1,)


def _preview_app() -> None:
    import streamlit as st

    from bfs2.ui.streamlit_app.pages.load_data import render_image_preview

    meta = {
        "channels": ["DAPI", "GFP", "RFP", "BF"],
        "num_channels": 4,
        "num_timepoints": 1,
        "num_z": 1,
        "scenes": [],
    }
    render_image_preview("/data/a.tif", st.session_state["role_params"], meta)


@pytest.mark.unit
class TestPreviewChannelCheckboxes:
    """The checkboxes render_image_preview draws follow the nuclei / cell channels."""

    @pytest.fixture
    def app(self, monkeypatch):
        pytest.importorskip("PIL")
        from streamlit.testing.v1 import AppTest

        from bfs2.ui.streamlit_app.pages import load_data

        monkeypatch.setattr(load_data, "PIL_AVAILABLE", True)
        monkeypatch.setattr(load_data, "BIOIO_AVAILABLE", True)
        at = AppTest.from_function(_preview_app, default_timeout=60)
        at.session_state["preview_selected_channels_last"] = [1]
        at.session_state["role_params"] = {
            "nuclei_channel_index": "0",
            "nuclei_channel_index_secondary": "-1",
            "cyto_channel_index": "2",
        }
        return at

    @staticmethod
    def _checked(at) -> list[int]:
        return [i for i in range(4) if at.checkbox(key=f"prev_ch_{i}").value]

    def test_fresh_session_prechecks_nuclei_and_cell_channels(self, app):
        app.run()
        assert not app.exception
        assert self._checked(app) == [0, 2]

    def test_manual_pick_sticks_while_roles_are_unchanged(self, app):
        app.run()
        app.checkbox(key="prev_ch_1").check().run()
        app.run()
        assert self._checked(app) == [0, 1, 2]

    def test_changing_the_nuclei_channel_reseeds_the_checkboxes(self, app):
        app.run()
        app.checkbox(key="prev_ch_1").check().run()
        app.session_state["role_params"]["nuclei_channel_index"] = "1"
        app.run()
        assert self._checked(app) == [1, 2]

    def test_unset_roles_keep_the_fluorescence_fallback(self, app):
        app.session_state["preview_selected_channels_last"] = None
        app.session_state["role_params"] = {"nuclei_channel_index": "", "cyto_channel_index": ""}
        app.run()
        assert self._checked(app) == [0, 1, 2]

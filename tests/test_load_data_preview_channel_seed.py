"""Tests for _resolve_preview_channel_seed (image-preview channel persistence).

The image-preview channel checkboxes must not reset to defaults every time the
user switches which image is inspected. The seed resolver keeps the last
selection across images (filtered to the new image's valid channels) and falls
back to fluorescence defaults only when nothing carries over.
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

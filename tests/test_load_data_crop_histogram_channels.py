"""Tests for _resolve_crop_histogram_channels (ROI preview channel resolution).

The ROI Detection Channel widget on the Load Data page must drive the histogram
preview primary channel. This module verifies that helper honors the user's
explicit ``crop_roi_channel`` selection instead of hard-coding LF nuclei when
label-free crop is enabled.
"""

from __future__ import annotations

import pytest


@pytest.mark.unit
class TestResolveCropHistogramChannels:
    """Pure-function tests for _resolve_crop_histogram_channels."""

    def test_lf_user_picks_cell_channel_returns_cell_as_primary(self):
        """User selects LF cell → primary is LF cell, overlay is LF nuclei."""
        from bfs2.ui.streamlit_app.pages.load_data import _resolve_crop_histogram_channels

        # 3 real channels (0,1,2); LF virtuals at 3 (nuclei) and 4 (cell)
        params = {"lf_nuclei_channel_index": "3", "lf_cell_channel_index": "4"}

        primary, secondary = _resolve_crop_histogram_channels(roi_channel=4, params=params, crop_use_lf=True)

        assert primary == 4
        assert secondary == 3

    def test_lf_user_picks_nuclei_channel_returns_nuclei_as_primary(self):
        """User selects LF nuclei → primary is LF nuclei, overlay is LF cell."""
        from bfs2.ui.streamlit_app.pages.load_data import _resolve_crop_histogram_channels

        params = {"lf_nuclei_channel_index": "3", "lf_cell_channel_index": "4"}

        primary, secondary = _resolve_crop_histogram_channels(roi_channel=3, params=params, crop_use_lf=True)

        assert primary == 3
        assert secondary == 4

    def test_lf_user_picks_real_channel_returns_that_channel(self):
        """User selects a real fluorescent channel while LF is on → that's primary."""
        from bfs2.ui.streamlit_app.pages.load_data import _resolve_crop_histogram_channels

        params = {"lf_nuclei_channel_index": "3", "lf_cell_channel_index": "4"}

        primary, secondary = _resolve_crop_histogram_channels(roi_channel=0, params=params, crop_use_lf=True)

        assert primary == 0
        # Overlay is LF cell since it differs from the user's pick
        assert secondary == 4

    def test_lf_with_no_lf_cell_only_nuclei(self):
        """LF nuclei model only → overlay is None when user picked nuclei itself."""
        from bfs2.ui.streamlit_app.pages.load_data import _resolve_crop_histogram_channels

        params = {"lf_nuclei_channel_index": "3"}

        primary, secondary = _resolve_crop_histogram_channels(roi_channel=3, params=params, crop_use_lf=True)

        assert primary == 3
        assert secondary is None

    def test_fl_mode_uses_cyto_as_secondary(self):
        """Fluorescent mode → secondary is cyto channel when distinct."""
        from bfs2.ui.streamlit_app.pages.load_data import _resolve_crop_histogram_channels

        params = {"nuclei_channel_index": "0", "cyto_channel_index": "1"}

        primary, secondary = _resolve_crop_histogram_channels(roi_channel=0, params=params, crop_use_lf=False)

        assert primary == 0
        assert secondary == 1

    def test_fl_mode_cyto_same_as_roi_returns_none(self):
        """FL mode with cyto == roi_channel → no secondary overlay."""
        from bfs2.ui.streamlit_app.pages.load_data import _resolve_crop_histogram_channels

        params = {"nuclei_channel_index": "0", "cyto_channel_index": "1"}

        primary, secondary = _resolve_crop_histogram_channels(roi_channel=1, params=params, crop_use_lf=False)

        assert primary == 1
        assert secondary is None

    def test_fl_mode_no_cyto_configured(self):
        """FL mode with cyto_channel_index=-1 (unset) → no secondary."""
        from bfs2.ui.streamlit_app.pages.load_data import _resolve_crop_histogram_channels

        params = {"nuclei_channel_index": "0", "cyto_channel_index": "-1"}

        primary, secondary = _resolve_crop_histogram_channels(roi_channel=0, params=params, crop_use_lf=False)

        assert primary == 0
        assert secondary is None

    def test_lf_params_missing_entirely(self):
        """LF on but indices not yet populated → primary still user's pick."""
        from bfs2.ui.streamlit_app.pages.load_data import _resolve_crop_histogram_channels

        params: dict = {}

        primary, secondary = _resolve_crop_histogram_channels(roi_channel=4, params=params, crop_use_lf=True)

        assert primary == 4
        assert secondary is None

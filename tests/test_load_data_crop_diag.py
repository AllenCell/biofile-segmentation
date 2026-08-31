"""Load Data: object-count crop diagnostics and metadata-trace gating.

Two fixes that shipped together after a remote-ND2 crop run produced ``Z[0:153]`` on
every scene and hundreds of ``[metadata] ...`` lines:

* ``_calculate_crop_for_file`` now passes an ``obj_diag_tag``, so ``BFS_CROP_DIAG_DIR``
  captures the object-count Z detector's inputs for crops started from the UI — not
  only for ``bfs preprocess``. Without it the Z extent could not be replayed offline
  and every tuning iteration meant re-reading the raw file.
* The ``[metadata]`` stderr traces sit OUTSIDE ``@st.cache_data``, so they fired on
  every rerun and read like repeated extraction when nothing was being extracted.
  They are now gated on Debug Mode.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("streamlit")

from bfs2.ui.streamlit_app.app import console_debug_enabled  # noqa: E402
from bfs2.ui.streamlit_app.pages.load_data import _calculate_crop_for_file, _metadata_debug  # noqa: E402

pytestmark = pytest.mark.unit


def test_calculate_crop_for_file_passes_obj_diag_tag():
    """The UI crop path tags the object-count diagnostic with ``{stem}_S{scene}``.

    Same tag shape as ``raw_extraction``'s, so a UI crop and a batch crop of the same
    scene land on one ``.npz``.
    """
    captured: dict = {}

    def fake_coords(volume, **kwargs):
        captured.update(kwargs)
        return (0, 4, 0, 8, 0, 8), (4, 8, 8), (4, 8, 8)

    vol = np.zeros((4, 8, 8), np.uint16)
    with (
        patch("bfs2.preprocessing.crop.calculate_test_crop_coords", fake_coords),
        patch("bfs2.ui.streamlit_app.pages.load_data.get_cached_zstack_for_crop", lambda *a, **k: vol),
    ):
        _, _, coords, error = _calculate_crop_for_file(
            "/data/plate_3_5.nd2",
            0,
            0,
            100,
            False,
            False,
            {"channel_count": "1", "crop_use_gpu": "false"},
            scene_idx=2,
        )

    assert error is None
    assert coords == (0, 4, 0, 8, 0, 8)
    assert captured["obj_diag_tag"] == "plate_3_5_S2"


def test_calculate_crop_for_file_tags_url_scene():
    """Remote inputs tag by the URL's file stem, matching the extractor's scene folders."""
    captured: dict = {}

    def fake_coords(volume, **kwargs):
        captured.update(kwargs)
        return (0, 4, 0, 8, 0, 8), (4, 8, 8), (4, 8, 8)

    vol = np.zeros((4, 8, 8), np.uint16)
    with (
        patch("bfs2.preprocessing.crop.calculate_test_crop_coords", fake_coords),
        patch("bfs2.ui.streamlit_app.pages.load_data.get_cached_zstack_for_crop", lambda *a, **k: vol),
    ):
        _calculate_crop_for_file(
            "https://s3.us-west-2.amazonaws.com/bucket/093/3500008558_20260424_40X_3_5.nd2",
            0,
            0,
            100,
            False,
            False,
            {"channel_count": "1", "crop_use_gpu": "false"},
            scene_idx=3,
        )

    assert captured["obj_diag_tag"] == "3500008558_20260424_40X_3_5_S3"


def test_metadata_debug_silent_when_console_debug_off(capsys):
    with patch("bfs2.ui.streamlit_app.pages.load_data.st") as mock_st:
        mock_st.session_state = {"_console_debug_on": False}
        _metadata_debug("[metadata] should not appear\n")
    assert capsys.readouterr().err == ""


def test_metadata_debug_writes_when_console_debug_on(capsys):
    with patch("bfs2.ui.streamlit_app.pages.load_data.st") as mock_st:
        mock_st.session_state = {"_console_debug_on": True}
        _metadata_debug("[metadata] trace\n")
    assert "[metadata] trace" in capsys.readouterr().err


def test_console_debug_enabled_defaults_on_before_first_resolve():
    """Read-only accessor mirrors ``resolve_console_debug``'s default (verbose out of
    the box), so a trace emitted before the dispatcher's first run is not swallowed."""
    assert console_debug_enabled({}) is True
    assert console_debug_enabled({"_console_debug_on": False}) is False

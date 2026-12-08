"""The Track page's "Skip if exists" is decided per position.

The page used to return "Tracking output exists. Skipping" when any position had output, so a
project with some positions tracked never tracked the others, and a pipeline run took the stage for
complete. These drive the real page action (Streamlit and the job runner stubbed out).
"""

from __future__ import annotations

import pytest

pytest.importorskip("streamlit")

from tests.test_ui.test_track_page_request_parity import _PIXEL_CSV, _dirs, _gui  # noqa: E402

pytestmark = pytest.mark.unit

# The fixture CSV tracks channel 2 of segmented/nuc_masks with track_skip_existing on.
_POSITIONS = ("plate_S0", "plate_S1", "plate_S2")


def _project(project_root, tracked: tuple[str, ...]):
    masks_dir, output_dir = _dirs(project_root)
    for position in _POSITIONS:
        (masks_dir / position).mkdir(parents=True)
        (masks_dir / position / f"{position}_C2_T0001_cp_masks.tif").touch()
    for position in tracked:
        (output_dir / position).mkdir(parents=True)
        for name in ("tracking_data.json", "object_id_to_track_id.csv"):
            (output_dir / position / name).write_text("{}", encoding="utf-8")


def _page(monkeypatch):
    from bfs2.ui.streamlit_app.pages import track

    skips: list[str] = []
    monkeypatch.setattr(track, "note_stage_skipped", skips.append)
    return track, skips


def _shown(track, kind: str) -> list[str]:
    return [str(call.args[0]) for call in getattr(track.st, kind).call_args_list]


def test_a_project_with_some_positions_tracked_tracks_the_others(tmp_path, monkeypatch):
    assert _PIXEL_CSV["track_skip_existing"] == "TRUE"
    _project(tmp_path, tracked=("plate_S1",))
    track, skips = _page(monkeypatch)

    request = _gui(_PIXEL_CSV, tmp_path, monkeypatch)

    assert request.skip_existing is True  # run_tracking leaves plate_S1 as it is
    assert skips == []  # the stage ran: it did not report "nothing left to do"
    assert not [text for text in _shown(track, "warning") if "Tracking output exists" in text]
    assert "1 position(s) already have tracking output and are skipped; tracking the other 2." in _shown(track, "info")


def test_a_project_with_every_position_tracked_skips_and_says_so(tmp_path, monkeypatch):
    _project(tmp_path, tracked=_POSITIONS)
    track, skips = _page(monkeypatch)

    refused: list[str] = []
    assert _gui(_PIXEL_CSV, tmp_path, monkeypatch, refused=refused) is None  # no job was started

    assert refused == []  # a skip, not an error
    assert skips == ["tracking"]
    assert [text for text in _shown(track, "warning") if "Tracking output exists" in text]


def test_a_position_cut_off_while_it_was_saved_is_tracked_again(tmp_path, monkeypatch):
    """tracking_data.json without the label table is not a finished position."""
    _project(tmp_path, tracked=_POSITIONS)
    _masks_dir, output_dir = _dirs(tmp_path)
    (output_dir / "plate_S2" / "object_id_to_track_id.csv").unlink()
    track, skips = _page(monkeypatch)

    request = _gui(_PIXEL_CSV, tmp_path, monkeypatch)

    assert request.skip_existing is True and skips == []
    assert "2 position(s) already have tracking output and are skipped; tracking the other 1." in _shown(track, "info")


def test_the_summary_says_how_many_positions_were_skipped(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from bfs2.ui.streamlit_app.pages import track

    def _summary(result: dict) -> str:
        fake_st = MagicMock()
        monkeypatch.setattr(track, "st", fake_st)
        track._render_tracking_summary(SimpleNamespace(status="completed", result=result))
        return fake_st.success.call_args.args[0]

    assert _summary({"success": True, "num_tracks": 12}) == "Tracking complete! 12 tracks found"
    assert _summary({"success": True, "num_tracks": 12, "groups_skipped": 3}) == (
        "Tracking complete! 12 tracks found in the positions tracked now (3 already tracked position(s) were skipped)"
    )

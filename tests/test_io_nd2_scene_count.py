"""A file may not hold every scene its metadata declares.

``XYPosLoop`` in ``ImageMetadataLV!`` records the positions NIS-Elements was
*configured* to acquire. An acquisition split across many ``.nd2`` parts -- one
scene per file -- carries that full count in every part, so a single-scene file
can advertise 113 or 383 scenes. The reader used to trust it, the UI offered
those scenes, and reading one computed a frame index past the end of the
chunkmap: ``Frame not found: t=0, c=0, z=50, s=1 (frame_idx=355). Available
frames: 0-304``.
"""

from __future__ import annotations

import pytest


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "declared", "num_t", "num_z", "channel_factor", "sequence_count", "expected"),
    [
        # Genuine multi-scene files must never be reduced -- both layouts are
        # supported inputs and their frame counts corroborate the scene count.
        ("multiscene interleaved", 20, 1, 305, 1, 6100, 20),
        ("multiscene large", 113, 1, 305, 1, 34465, 113),
        ("multiscene separate channels", 8, 1, 50, 4, 1600, 8),
        ("multiscene timelapse", 6, 3, 20, 1, 360, 6),
        # One scene per file, metadata declaring the whole experiment.
        ("split part declaring 113", 113, 1, 305, 1, 305, 1),
        ("split part declaring 383", 383, 1, 305, 1, 305, 1),
        # Unknown dimensions must leave the declared value alone rather than
        # guessing: clamping on incomplete information would hide real scenes.
        ("unknown frame count", 113, 1, 305, 1, 0, 113),
        ("unknown z", 113, 1, 0, 1, 305, 113),
        ("declared already below present", 2, 1, 305, 1, 34465, 2),
        # Truncated mid-scene: fewer frames than one whole scene. Reported as a
        # single incomplete scene, never as the declared count (which would keep
        # offering unreadable scenes) and never as zero (which would hide the
        # partial data that is still readable).
        ("truncated first scene", 113, 1, 305, 1, 150, 1),
        ("truncated, single declared", 1, 1, 305, 1, 150, 1),
        ("truncated multiscene", 20, 1, 305, 1, 610 - 1, 1),
    ],
)
def test_scenes_present_in_file(
    name: str,
    declared: int,
    num_t: int,
    num_z: int,
    channel_factor: int,
    sequence_count: int,
    expected: int,
):
    """Test that a declared scene count is clamped only when frames contradict it."""
    from bfs2.io.remote_file_utils import scenes_present_in_file

    got = scenes_present_in_file(declared, num_t, num_z, channel_factor, sequence_count)
    assert got == expected, (
        f"{name}: declared {declared} scenes with sequence_count={sequence_count}, "
        f"num_t={num_t}, num_z={num_z}, channel_factor={channel_factor} -> expected "
        f"{expected} but got {got}. Reducing a genuine multi-scene file hides data; "
        f"leaving a split part inflated makes the UI offer unreadable scenes."
    )


@pytest.mark.unit
def test_scene_reconciliation_is_not_exempted_for_xyposloop_counts():
    """Test that the clamp is applied even when the count came from XYPosLoop.

    The reconciliation used to be skipped entirely when ``scenes_from_loop`` was
    true, on the grounds that XYPosLoop is authoritative. It is authoritative
    about the *acquisition*, not about this *file*, which is exactly the case
    that broke: every split part declares the full experiment.
    """
    import inspect

    from bfs2.io import remote_file_utils

    source = inspect.getsource(remote_file_utils.RemoteND2Reader._parse_experiment_loops)
    assert "and not scenes_from_loop" not in source, (
        "The scene-count reconciliation must not be exempted for XYPosLoop-derived "
        "counts: a split acquisition carries the full configured count in every "
        "part, so the exemption lets a one-scene file advertise every position."
    )
    assert "scenes_present_in_file(" in source, (
        "_parse_experiment_loops must clamp the declared scene count through "
        "scenes_present_in_file so the reader never offers a scene the chunkmap "
        "cannot serve."
    )

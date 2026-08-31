"""An ND2 whose experiment record never finalized must read as Z, not T.

NIS-Elements writes the experiment record when an acquisition closes. One that
never finalized leaves a typeless stub -- ``eType=0`` (``LoopType.Unknown``)
carrying a bare ``uiCount``, with none of the trailing chunks (``ImageTextInfoLV!``,
``ImageEventsLV!``, ``CustomData|AcqFramesCache!``, ``CustomDataVar|*``). NIS
itself will not open such a file, and ``nd2`` raises ``NotImplementedError`` on
it, but the pixel data is intact and readable.

The reader used to charge those unexplained frames to T, which turned a 305-plane
Z stack into a 305-timepoint movie with ``Z=1`` -- the values are right but the
axis labels are swapped, so the whole volume is dropped and the detected crop box
collapses to ``Z[0:1]``. Observed on 116 of 379 files in barcode 3500008816.
"""

from __future__ import annotations

import pytest


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "stub", "loop_counts", "num_t", "num_z", "frames_per_tz", "sequence_count", "expected"),
    [
        # The bug: the record exists but its typeless stub yields no loop.
        # 305 frames, 4 interleaved components -> 305 Z slices.
        ("unfinalized stub", True, {}, 1, 1, 1, 305, 305),
        ("unfinalized stub, separate channels", True, {}, 1, 1, 4, 1220, 305),
        # A stub file truncated mid-group keeps its COMPLETE groups: 1221 frames
        # at 4 per slice is 305 whole Z slices plus a partial one. Floor division
        # is deliberate here -- declining to answer (returning 0) would fall
        # through to the `num_timepoints == 1` branch below it, which infers
        # 1221 // 4 = 305 *timepoints* and restores exactly the bug this fixes.
        ("unfinalized stub, truncated final group", True, {}, 1, 1, 4, 1221, 305),
        # NO experiment record at all is the long-supported 2D-timelapse case:
        # unexplained frames are timepoints and must stay that way. This is the
        # distinction the whole guard turns on.
        ("no record, 2D timelapse interleaved", False, {}, 1, 1, 1, 61, 0),
        ("no record, 2D timelapse separate channels", False, {}, 1, 1, 4, 244, 0),
        # A file that recorded ANY loop is never touched -- most importantly a
        # real timelapse, whose TimeLoop/NETimeLoop/ManTimeLoop lands in
        # loop_counts as "T". Charging its frames to Z would be the regression.
        ("3D timelapse", True, {"T": 800, "W": 1, "Z": 101}, 800, 101, 101, 80800, 0),
        ("2D timelapse", True, {"T": 500, "W": 1}, 500, 1, 1, 500, 0),
        ("z stack", True, {"W": 1, "Z": 305}, 1, 305, 305, 305, 0),
        ("multi-scene z stack", True, {"P": 113, "W": 1, "Z": 305}, 1, 305, 305, 34465, 0),
        # Only a loopless record with both axes still unset qualifies; anything
        # already resolved is left to the existing inference branches.
        ("stub but T already known", True, {}, 12, 1, 1, 305, 0),
        ("stub but Z already known", True, {}, 1, 50, 50, 305, 0),
        # Nothing to divide by / nothing to divide -> no opinion.
        ("unknown frame count", True, {}, 1, 1, 1, 0, 0),
        ("zero frames_per_tz", True, {}, 1, 1, 0, 305, 0),
        # A single frame is not a stack; leave it as the 1x1 it already is.
        ("single frame", True, {}, 1, 1, 1, 1, 0),
    ],
)
def test_z_slices_from_unlabeled_frames(
    name: str,
    stub: bool,
    loop_counts: dict[str, int],
    num_t: int,
    num_z: int,
    frames_per_tz: int,
    sequence_count: int,
    expected: int,
):
    """Test that unaccounted frames become Z only for a corrupt (not absent) record."""
    from bfs2.io.remote_file_utils import z_slices_from_unlabeled_frames

    got = z_slices_from_unlabeled_frames(
        loop_counts, num_t, num_z, frames_per_tz, sequence_count, stub_experiment_record=stub
    )
    assert got == expected, (
        f"{name}: stub_experiment_record={stub} loop_counts={loop_counts} num_t={num_t} "
        f"num_z={num_z} frames_per_tz={frames_per_tz} sequence_count={sequence_count} -> expected "
        f"{expected} but got {got}. Claiming Z for a file that recorded a time loop, or for one "
        f"carrying no experiment record at all, would collapse a real timelapse; declining it for "
        f"an unfinalized stub leaves a Z stack mislabelled as a movie and drops the volume."
    )


@pytest.mark.unit
def test_absent_and_corrupt_records_diverge_on_identical_frame_counts():
    """Test that the two cases are told apart by the record alone.

    The 2D-timelapse case and the unfinalized-3D case are numerically
    indistinguishable -- same empty loop_counts, same T=Z=1, same leftover
    frames. Only the presence of ``ImageMetadataLV!`` separates them, so a
    refactor that drops the flag would silently reintroduce the swap.
    """
    from bfs2.io.remote_file_utils import z_slices_from_unlabeled_frames

    args = ({}, 1, 1, 1, 305)
    assert z_slices_from_unlabeled_frames(*args, stub_experiment_record=True) == 305
    assert z_slices_from_unlabeled_frames(*args, stub_experiment_record=False) == 0


@pytest.mark.unit
def test_timelapse_loop_counts_are_never_overridden():
    """Test that any recorded loop disqualifies the Z fallback.

    The guard is ``loop_counts`` being empty, not the absence of a ``T`` key --
    a file that recorded only a wavelength or position loop still knows more
    than nothing, and guessing Z for it would be unfounded.
    """
    from bfs2.io.remote_file_utils import z_slices_from_unlabeled_frames

    for loops in ({"T": 2}, {"Z": 2}, {"P": 2}, {"W": 1}):
        assert z_slices_from_unlabeled_frames(loops, 1, 1, 1, 305, stub_experiment_record=True) == 0, (
            f"loop_counts={loops} records a loop, so the frames are already "
            f"accounted for and must not be reassigned to Z."
        )


@pytest.mark.unit
def test_unfinalized_branch_precedes_the_timepoint_fallback():
    """Test that the Z branch is reached before frames can be charged to T.

    The pre-existing ``elif num_timepoints == 1`` branch infers T from any
    leftover frames and would swallow the unfinalized case if it ran first --
    that ordering is the bug, so it must stay asserted.
    """
    import inspect

    from bfs2.io import remote_file_utils

    source = inspect.getsource(remote_file_utils.RemoteND2Reader._parse_experiment_loops)
    z_at = source.find("z_slices_from_unlabeled_frames")
    t_at = source.find("possible_t = ")
    assert z_at != -1, "The unfinalized-ND2 Z fallback is no longer wired into _parse_experiment_loops."
    assert t_at != -1, "The timepoint inference branch vanished; this guard needs rewriting."
    assert z_at < t_at, (
        "The timepoint inference must not precede the unfinalized-ND2 check: a loopless "
        "file satisfies `num_timepoints == 1` and would have all its Z slices charged to T."
    )


@pytest.mark.unit
def test_an_unmapped_loop_type_is_not_a_stub():
    """Test that a real loop we don't map to an axis disqualifies the fallback.

    ``loop_counts`` is empty for three different files: one with no experiment
    record, one whose only loop is a type the parser doesn't map to an axis
    (``PolarLoop``, ``CustomLoop``), and the unfinalized stub. Only the last is
    ours. Keying on empty ``loop_counts`` alone would claim the middle one's
    frames as Z on the strength of a parser gap rather than a corrupt file.
    """
    from bfs2.io.remote_file_utils import z_slices_from_unlabeled_frames

    assert z_slices_from_unlabeled_frames({}, 1, 1, 1, 305, stub_experiment_record=False) == 0, (
        "a record carrying a loop of an unmapped-but-real type must be left alone"
    )


@pytest.mark.unit
def test_unmapped_loop_types_are_tracked_by_the_parser():
    """Test that the parser actually records having seen an unmapped loop type.

    The helper above can only be correct if its caller distinguishes the cases.
    The parser has a branch for a non-empty, non-zero loop type it does not map;
    that branch must flag the file so the stub test downstream is not satisfied
    purely by the parser's own coverage gap.
    """
    import inspect

    from bfs2.io import remote_file_utils

    source = inspect.getsource(remote_file_utils.RemoteND2Reader._parse_experiment_loops)
    assert "unparsed_loop_type_seen = True" in source, (
        "the parser no longer flags loop types it cannot map; a PolarLoop/CustomLoop file "
        "would be indistinguishable from an unfinalized stub and have its frames claimed as Z."
    )
    assert "not unparsed_loop_type_seen" in source, "the stub test no longer consults the unmapped-loop flag"

    # The stub must be recognised POSITIVELY, not inferred from "nothing else
    # matched": an ImageMetadataLV! that fails to decode, or carries no loop at
    # all, also leaves _loop_counts empty and is not an unfinalized stub.
    assert "typeless_loop_seen = True" in source, (
        "the parser no longer records having actually seen an eType=0 loop; a file whose "
        "experiment chunk failed to decode would be misread as a stub."
    )
    assert "stub_experiment_record=(typeless_loop_seen" in source, (
        "the stub test must require a typeless loop to have been observed, not merely the absence of a recognised one."
    )


@pytest.mark.unit
def test_an_undecodable_experiment_record_is_not_a_stub():
    """Test that failing to parse the experiment chunk does not imply a stub.

    ``_parse_experiment_loops`` swallows a decode failure and logs a warning,
    leaving ``_loop_counts`` empty — indistinguishable by count alone from the
    typeless stub. Claiming Z there would reassign frames on the strength of a
    parse error rather than an observed eType=0 loop.
    """
    from bfs2.io.remote_file_utils import z_slices_from_unlabeled_frames

    assert z_slices_from_unlabeled_frames({}, 1, 1, 1, 305, stub_experiment_record=False) == 0

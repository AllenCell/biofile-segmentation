"""A file may not hold every scene its metadata declares.

``XYPosLoop`` in ``ImageMetadataLV!`` records the positions NIS-Elements was
*configured* to acquire. An acquisition split across many ``.nd2`` parts -- one
scene per file -- carries that full count in every part, so a single-scene file
can advertise 113 or 383 scenes. The reader used to trust it, the UI offered
those scenes, and reading one computed a frame index past the end of the
chunkmap: ``Frame not found: t=0, c=0, z=50, s=1 (frame_idx=355). Available
frames: 0-304``.

The opposite case looks the same to a frame count: one multi-position timelapse
stopped early. Its frames are stored T -> position -> Z, so it is short on the
last timepoint, and dropping a scene instead made every scene mix positions.
"""

from __future__ import annotations

import numpy as np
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


def _parse_synthetic_nd2(
    monkeypatch,
    *,
    positions: int,
    timepoints: int,
    num_z: int,
    sequence_count: int,
    frames_in_chunkmap: int,
    acquired_positions: int | None = None,
    stage_xy: bool = True,
    channels: int = 1,
    drift_um_per_timepoint: float = 0.0,
    position_xy: list[tuple[float, float]] | None = None,
    stack_x_jitter_um: tuple[float, ...] = (0.0,),
):
    """Run the real ``_parse_experiment_loops`` over a synthetic multi-position timelapse.

    Frames are laid out T -> position -> Z, as NIS writes them; ``channels`` > 1
    stores each channel as its own frame, T -> position -> C -> Z. ``sequence_count``
    is the header's ``uiSequenceCount`` and ``frames_in_chunkmap`` the image frames
    the chunkmap lists; they differ on a real stopped run. Stage X/Y are sized for
    the planned frame count and zero past the frames acquired, as NIS leaves a
    stopped run. Timepoints start 60 s apart in the acquisition-time cache.

    ``acquired_positions`` < ``positions`` makes the file a part of a split
    acquisition instead: it declares every position but holds only that many,
    each for every timepoint, and its stage X/Y cover just those frames.

    ``drift_um_per_timepoint`` moves the stage in X by that much at each timepoint,
    holding it still within a stack. ``position_xy`` places each position (default
    1000 um apart in X), and ``stack_x_jitter_um`` offsets successive stacks in X,
    repeating.

    Returns the parsed reader and the position each frame was really acquired at.
    """
    pytest.importorskip("nd2")
    from nd2._parse import _chunk_decode, _clx_lite

    from bfs2.io.remote_file_utils import RemoteND2Reader

    frames_per_stack = channels * num_z
    if acquired_positions is None:
        acquired_at = (np.arange(timepoints * positions * frames_per_stack) // frames_per_stack) % positions
        timepoint_of = np.arange(len(acquired_at)) // (positions * frames_per_stack)
    else:
        acquired_at = np.arange(frames_in_chunkmap) // (timepoints * frames_per_stack)
        timepoint_of = (np.arange(len(acquired_at)) // frames_per_stack) % timepoints
    if position_xy is None:
        position_xy = [(1000.0 * (p + 1), -500.0 * (p + 1)) for p in range(positions)]
    jitter = np.asarray(stack_x_jitter_um)[(np.arange(len(acquired_at)) // frames_per_stack) % len(stack_x_jitter_um)]
    x = np.array(position_xy)[acquired_at, 0] + drift_um_per_timepoint * timepoint_of + jitter
    y = np.array(position_xy)[acquired_at, 1]
    frame = np.arange(len(acquired_at))
    frames_per_timepoint = positions * frames_per_stack
    acq_times_ms = (frame // frames_per_timepoint) * 60_000.0 + (frame % frames_per_timepoint) * 10.0
    x[frames_in_chunkmap:] = 0.0
    y[frames_in_chunkmap:] = 0.0

    experiment = {
        "eType": 1,
        "uLoopPars": {"uiCount": timepoints},
        "ppNextLevelEx": {
            "0": {
                "eType": 2,
                "uLoopPars": {"uiCount": positions},
                "ppNextLevelEx": {"0": {"eType": 4, "uLoopPars": {"uiCount": num_z, "dZStep": 0.5}}},
            }
        },
    }
    payloads = {b"ImageMetadataLV!": b"\x00", b"CustomData|AcqTimesCache!": acq_times_ms.tobytes()}
    if stage_xy:
        payloads[b"CustomData|X!"] = x.tobytes()
        payloads[b"CustomData|Y!"] = y.tobytes()
    by_offset = dict(enumerate(payloads.values()))
    monkeypatch.setattr(_chunk_decode, "read_nd2_chunk", lambda _f, offset, *_a, **_k: by_offset[offset])
    monkeypatch.setattr(_clx_lite, "json_from_clx_lite_variant", lambda *_a, **_k: {"SLxExperiment": experiment})
    monkeypatch.setattr(RemoteND2Reader, "_initialize", lambda self: None)

    reader = RemoteND2Reader("synthetic.nd2")
    reader._chunkmap = {key: (i, 0) for i, key in enumerate(payloads)}
    reader._chunkmap.update({f"ImageDataSeq|{i}!".encode(): (1000 + i, 0) for i in range(frames_in_chunkmap)})
    reader.sequence_count = sequence_count
    reader.num_channels = channels
    reader.component_count = 1
    reader._channels_interleaved = False
    reader._parse_experiment_loops()
    return reader, acquired_at


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "sequence_count", "frames_in_chunkmap", "expected_timepoints"),
    [
        # 3 positions x 4 timepoints x 5 planes, the last stack one plane short:
        # the 3500008054 arithmetic (3 x 103 x 305 - 1), which read as 2 scenes.
        ("last stack one plane short", 59, 59, 3),
        # Its header also promised frames the chunkmap never listed (94,244 vs
        # 93,851): completeness is judged on the frames that can be read.
        ("header promises unwritten frames", 59, 37, 2),
        # Stopped on a stack boundary that is also a whole number of "scenes" of
        # 4 timepoints (40 = 2 x 4 x 5): the count alone reads as 2 full scenes.
        ("stopped on a whole-scene boundary", 40, 40, 2),
    ],
)
def test_stopped_multiposition_timelapse_keeps_every_position_and_drops_the_partial_timepoint(
    monkeypatch, name: str, sequence_count: int, frames_in_chunkmap: int, expected_timepoints: int
):
    """Test that a stopped T -> position -> Z run reads as all its positions, each on its own stacks."""
    positions, timepoints, num_z = 3, 4, 5
    reader, acquired_at = _parse_synthetic_nd2(
        monkeypatch,
        positions=positions,
        timepoints=timepoints,
        num_z=num_z,
        sequence_count=sequence_count,
        frames_in_chunkmap=frames_in_chunkmap,
    )

    assert (reader.num_scenes, reader.num_timepoints, reader.num_z) == (positions, expected_timepoints, num_z), (
        f"{name}: expected {positions} scenes x {expected_timepoints} complete timepoints x {num_z} Z, got "
        f"{reader.num_scenes} x {reader.num_timepoints} x {reader.num_z}. Frames are stored time-outer, so a "
        f"stopped run is short on its last timepoint, not on a whole position."
    )
    for s in range(reader.num_scenes):
        for t in range(reader.num_timepoints):
            idx = reader.stack_frame_indices(t, s)
            assert max(idx) < frames_in_chunkmap, f"{name}: scene {s} t={t} addresses unwritten frames {idx}"
            assert set(acquired_at[idx].tolist()) == {s}, (
                f"{name}: scene {s} at t={t} reads frames {idx[0]}..{idx[-1]}, acquired at position(s) "
                f"{sorted(set(acquired_at[idx].tolist()))} -- the scene mixes positions."
            )
    assert reader.scene_positions == [(1000.0 * (p + 1), -500.0 * (p + 1)) for p in range(positions)], (
        f"{name}: the zero-filled stage XY of unacquired frames must not become a phantom (0, 0) scene; got "
        f"{reader.scene_positions}"
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "frames", "expected_timepoints"),
    [
        ("complete", 4 * 3 * 2 * 5, 4),
        ("stopped one plane short", 4 * 3 * 2 * 5 - 1, 3),
    ],
)
def test_separate_channel_frames_are_counted_once_per_stack(
    monkeypatch, name: str, frames: int, expected_timepoints: int
):
    """Test that a stack of 2 channels x 5 Z stored as separate frames reads as Z=5, not Z=10.

    The stage positions change once per stack, which is every channel's Z when
    channels are separate frames. Taking that run length as Z counted the channels
    twice once the channel factor was applied, and a complete file lost half its
    timepoints (or, before the timepoint cut existed, two of its three scenes).
    """
    positions, timepoints, num_z, channels = 3, 4, 5, 2
    reader, acquired_at = _parse_synthetic_nd2(
        monkeypatch,
        positions=positions,
        timepoints=timepoints,
        num_z=num_z,
        sequence_count=frames,
        frames_in_chunkmap=frames,
        channels=channels,
    )

    assert (reader.num_scenes, reader.num_timepoints, reader.num_z) == (positions, expected_timepoints, num_z), (
        f"{name}: expected {positions} scenes x {expected_timepoints} timepoints x {num_z} Z for {channels} "
        f"separate channels, got {reader.num_scenes} x {reader.num_timepoints} x {reader.num_z}."
    )
    for s in range(reader.num_scenes):
        for t in range(reader.num_timepoints):
            idx = reader.stack_frame_indices(t, s)
            assert len(idx) == channels * num_z and max(idx) < frames, f"{name}: scene {s} t={t} frames {idx}"
            assert set(acquired_at[idx].tolist()) == {s}, f"{name}: scene {s} at t={t} mixes positions"
    assert reader.time_interval_ms == 60_000.0, (
        f"{name}: the interval must step a whole timepoint (every position and channel), got "
        f"{reader.time_interval_ms} ms"
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "timepoints", "stage_xy"),
    [
        ("fewer timepoints than declared positions", 2, True),
        # 6 x 5 = 30 frames is two whole timepoints of 3 positions, so only the
        # stage positions say it is one position for all six timepoints.
        ("more timepoints than declared positions", 6, True),
        ("no stage positions, whole scenes", 6, False),
    ],
)
def test_split_acquisition_part_still_reads_as_the_positions_it_holds(
    monkeypatch, name: str, timepoints: int, stage_xy: bool
):
    """Test that one position of a split acquisition, declaring all three, reads as one scene of every timepoint."""
    num_z = 5
    reader, acquired_at = _parse_synthetic_nd2(
        monkeypatch,
        positions=3,
        timepoints=timepoints,
        num_z=num_z,
        sequence_count=timepoints * num_z,
        frames_in_chunkmap=timepoints * num_z,
        acquired_positions=1,
        stage_xy=stage_xy,
    )

    assert (reader.num_scenes, reader.num_timepoints, reader.num_z) == (1, timepoints, num_z), (
        f"{name}: a part holding one position for all {timepoints} timepoints must read as 1 scene x "
        f"{timepoints} timepoints x {num_z} Z, got {reader.num_scenes} x {reader.num_timepoints} x {reader.num_z}."
    )
    for t in range(timepoints):
        assert set(acquired_at[reader.stack_frame_indices(t, 0)].tolist()) == {0}, f"{name}: t={t} left the position"


@pytest.mark.unit
@pytest.mark.parametrize(
    (
        "name",
        "positions",
        "acquired_positions",
        "timepoints",
        "frames",
        "stage",
        "expected_scenes",
        "expected_timepoints",
    ),
    [
        # One position of a split acquisition: 6 timepoints x 5 Z, declaring 3
        # positions. Drifting 1.1 um per timepoint opens a position cluster at
        # every timepoint, so the clusters alone read as 6 positions.
        ("split part, one position drifting", 3, 1, 6, 30, {"drift_um_per_timepoint": 1.1}, 1, 6),
        # The same drift on a 3-position run stopped one plane short.
        ("stopped run, every position drifting", 3, None, 4, 59, {"drift_um_per_timepoint": 1.1}, 3, 3),
        # Two positions 2 um apart drifting 1.1 um per timepoint: stacks 1 apart
        # are a median 1.45 um apart and stacks 2 apart 1.1 um, which neither
        # confirms the cycle nor shows whole positions. The run stopped one plane
        # short, so it is not whole scenes and is cut to 3 timepoints of both.
        (
            "stopped run, two positions 2 um apart drifting",
            2,
            None,
            4,
            39,
            {"drift_um_per_timepoint": 1.1, "position_xy": [(1000.0, -500.0), (1002.0, -500.0)]},
            2,
            3,
        ),
        # One position whose stage jitters 2 um with the period of the 3 declared
        # positions: two of the cycle's phases sit at one place, so it is not a
        # 3-position cycle, and its 30 frames are one whole scene.
        ("split part, one position jittering with period 3", 3, 1, 6, 30, {"stack_x_jitter_um": (0.0, 2.0, 2.0)}, 1, 6),
    ],
)
def test_stage_drift_does_not_turn_one_position_into_several(
    monkeypatch,
    name: str,
    positions: int,
    acquired_positions: int | None,
    timepoints: int,
    frames: int,
    stage: dict,
    expected_scenes: int,
    expected_timepoints: int,
):
    """Test that drift or jitter in the stage positions reads neither layout as the other.

    Drift-opened position clusters must not make a split part read as a stopped
    multi-position run, and stage positions that cannot tell the two apart must
    not make a stopped run read as a split part.
    """
    num_z = 5
    reader, acquired_at = _parse_synthetic_nd2(
        monkeypatch,
        positions=positions,
        timepoints=timepoints,
        num_z=num_z,
        sequence_count=frames,
        frames_in_chunkmap=frames,
        acquired_positions=acquired_positions,
        **stage,
    )

    assert (reader.num_scenes, reader.num_timepoints, reader.num_z) == (
        expected_scenes,
        expected_timepoints,
        num_z,
    ), (
        f"{name}: expected {expected_scenes} scenes x {expected_timepoints} timepoints x {num_z} Z, got "
        f"{reader.num_scenes} x {reader.num_timepoints} x {reader.num_z}."
    )
    for s in range(reader.num_scenes):
        for t in range(reader.num_timepoints):
            idx = reader.stack_frame_indices(t, s)
            assert max(idx) < frames, f"{name}: scene {s} t={t} addresses unwritten frames {idx}"
            assert set(acquired_at[idx].tolist()) == {s}, (
                f"{name}: scene {s} at t={t} was acquired at position(s) {sorted(set(acquired_at[idx].tolist()))}"
            )


def _stage_xy(stack_positions: list[tuple[float, float]], frames_per_stack: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame stage X/Y for stacks at the given positions, still within each stack."""
    xy = np.repeat(np.array(stack_positions, dtype=np.float64), frames_per_stack, axis=0)
    return xy[:, 0], xy[:, 1]


_RUN = [(1000.0, -500.0), (2000.0, -1000.0), (3000.0, -1500.0)]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "stacks", "declared", "expected"),
    [
        ("3 positions, 4 timepoints", [_RUN[k % 3] for k in range(12)], 3, True),
        (
            "3 positions drifting 1.1 um per timepoint",
            [(_RUN[k % 3][0] + 1.1 * (k // 3), _RUN[k % 3][1]) for k in range(11)],
            3,
            True,
        ),
        ("one position, still", [_RUN[0]] * 6, 3, False),
        ("one position drifting 1.1 um per timepoint", [(1000.0 + 1.1 * k, -500.0) for k in range(6)], 3, False),
        (
            "one position jittering 2 um with period 3: two phases at one place",
            [(1000.0 + dx, -500.0) for dx in (0.0, 2.0, 2.0, 0.0, 2.0, 2.0)],
            3,
            None,
        ),
        (
            "two positions 2 um apart drifting 1.1 um per timepoint: recurring, not clearly",
            [(1000.0 + 2.0 * (k % 2) + 1.1 * (k // 2), -500.0) for k in range(7)],
            2,
            None,
        ),
        ("two whole positions of three", [_RUN[0]] * 4 + [_RUN[1]] * 4, 3, False),
        ("one timepoint: no stack one cycle later", _RUN, 3, None),
        ("one declared position", [_RUN[0]] * 6, 1, None),
        ("one stack", [_RUN[0]], 3, None),
        ("no position recorded", [(float("nan"), float("nan"))] * 6, 3, None),
        (
            "one phase never recorded: not shown to be its own position",
            [_RUN[0], _RUN[1], (float("nan"), float("nan"))] * 4,
            3,
            None,
        ),
    ],
)
def test_stacks_cycle_through_positions(name: str, stacks: list[tuple[float, float]], declared: int, expected):
    """Test that only stacks recurring every S stacks at S distinct positions read as an S-position cycle."""
    from bfs2.io.remote_file_utils import stacks_cycle_through_positions

    x, y = _stage_xy(stacks, 5)
    assert stacks_cycle_through_positions(x, y, 5, declared) is expected, name


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "declared", "num_t", "num_z", "frames", "positions_cycle", "expected"),
    [
        ("consistent", 3, 4, 5, 60, True, None),
        ("unknown frame count", 3, 4, 5, 0, True, None),
        ("single timepoint: the scene clamp is right", 3, 1, 5, 14, True, None),
        ("not one timepoint of every position", 3, 4, 5, 14, True, None),
        ("split part: the stacks do not cycle through the positions", 3, 6, 5, 30, False, None),
        ("positions unknown, whole scenes: keep the split-part reading", 3, 6, 5, 30, None, None),
        ("positions unknown, not whole scenes: stopped run", 3, 4, 5, 59, None, 3),
        ("stopped run", 3, 4, 5, 59, True, 3),
        ("stopped on a whole-scene boundary, positions cycling", 3, 4, 5, 40, True, 2),
        ("single position stopped early", 1, 4, 5, 13, None, 2),
    ],
)
def test_complete_timepoints_in_file(
    name: str, declared: int, num_t: int, num_z: int, frames: int, positions_cycle: bool | None, expected: int | None
):
    """Test that only a stopped multi-timepoint run has its timepoint count cut, to whole timepoints."""
    from bfs2.io.remote_file_utils import complete_timepoints_in_file

    got = complete_timepoints_in_file(declared, num_t, num_z, 1, frames, positions_cycle)
    assert got == expected, f"{name}: expected {expected} complete timepoints, got {got}"

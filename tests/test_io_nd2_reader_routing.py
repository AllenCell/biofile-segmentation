"""Every raw-ND2 read routes through RemoteND2Reader, never BioImage.

PR #635 stopped the Load Data / preprocess path from opening a local ND2 with
BioImage, because bioio routes ND2 through the ``nd2`` package and ``nd2``
refuses a file whose experiment record never finalized -- every loop in it is
typeless (``eType=0`` / ``LoopType.Unknown``), which passes ``nd2``'s
``loop_type > max(LoopType)`` guard, matches no branch, and raises
``NotImplementedError``. The pixel data in such a file is intact.

That fix covered the stages the barcode-3500008816 repair exercised and left
the rest of the codebase still reaching for BioImage on a raw ND2: the offset
stage, OME-Zarr conversion, channel alignment, and -- worse, because they catch
the exception and carry on with a wrong answer -- the channel-count and
scene-count lookups. These tests pin every one of those routes.

The spy readers follow the CZI routing tests in
``tests/test_preprocessing/test_raw_extraction.py``: construction is recorded
and asserted on, so a test proves *which* reader was selected rather than only
that the call did not raise.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest


class _SpyBioImage:
    """Fails the test if BioImage is constructed for an ND2."""

    def __init__(self, path, *args, **kwargs):
        raise AssertionError(f"BioImage must not be constructed for {path}")


class _FakeND2Reader:
    """Stands in for RemoteND2Reader, recording the paths it was opened on."""

    calls: list[str] = []

    def __init__(self, path, *args, **kwargs):
        type(self).calls.append(str(path))
        self.url = str(path)
        self.num_scenes = 3
        self.num_channels = 2
        self.num_timepoints = 4
        self.num_z = 5
        self.channels = ["EGFP", "mCherry"]
        self.read_zstack_args: list[dict] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read_zstack(self, t=0, c=0, s=0, **kwargs):
        self.read_zstack_args.append({"t": t, "c": c, "s": s})
        return np.full((5, 4, 4), c + 1, dtype=np.uint16)

    def to_dask(self):
        import dask.array as da

        return da.zeros((4, 2, 5, 4, 4), dtype=np.uint16)

    def close(self):
        pass


@pytest.fixture
def spy_nd2_reader(monkeypatch):
    """Patch RemoteND2Reader at its definition so every import site gets it."""
    from bfs2.io import remote_file_utils

    _FakeND2Reader.calls = []
    monkeypatch.setattr(remote_file_utils, "RemoteND2Reader", _FakeND2Reader)
    return _FakeND2Reader


# --- black_reference: the offset stage --------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "filename", "expected"),
    [
        # The slab the filename names, when it is in range.
        ("full S/C/T", "plate_S2_C1_T0003.tif", (2, 1, 2)),
        # T is 1-based on disk and 0-based in the reader.
        ("T is 1-based", "plate_S0_C0_T0001.tif", (0, 0, 0)),
        # Absent components default to the first slab.
        ("no indices at all", "plate.nd2", (0, 0, 0)),
        ("scene only", "plate_S1_C0_T0001.tif", (1, 0, 0)),
        # Out-of-range indices clamp to the first valid slab rather than raising
        # -- a stray index must not fail the file.
        ("scene past the end", "plate_S9_C0_T0001.tif", (0, 0, 0)),
        ("channel past the end", "plate_S0_C7_T0001.tif", (0, 0, 0)),
        ("timepoint past the end", "plate_S0_C0_T0099.tif", (0, 0, 0)),
    ],
)
def test_resolve_target_slab(name: str, filename: str, expected: tuple[int, int, int]):
    """Test that a per-slab filename resolves to its clamped (S, C, T) indices."""
    from bfs2.preprocessing.black_reference import resolve_target_slab

    got = resolve_target_slab(filename, 3, 2, 4)

    assert got == expected, (
        f"{name}: {filename!r} against a 3-scene / 2-channel / 4-timepoint file "
        f"resolved to {got}, expected {expected}. Reading the wrong slab writes "
        f"correct-looking pixels under the wrong S/C/T name."
    )


@pytest.mark.unit
def test_offset_stage_reads_nd2_with_remote_reader_not_bioimage(tmp_path, spy_nd2_reader, monkeypatch):
    """Test that the offset stage reads an ND2 without ever opening BioImage."""
    from bfs2.preprocessing import black_reference

    # A bioio whose BioImage explodes on construction: if the ND2 branch reaches
    # for it, the test fails with that assertion instead of silently passing.
    fake_bioio = types.ModuleType("bioio")
    fake_bioio.BioImage = _SpyBioImage
    monkeypatch.setitem(sys.modules, "bioio", fake_bioio)

    raw = tmp_path / "plate_S1_C1_T0002.nd2"
    raw.write_bytes(b"not really an nd2")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    status, message = black_reference.process_single_file_offset(
        raw_file=raw, output_dir=out_dir, in_path=tmp_path, offset_value=100
    )

    assert status == "success", f"offset stage failed on an ND2: {message}"
    assert spy_nd2_reader.calls == [str(raw)]


# --- postprocessing: OME-Zarr conversion ------------------------------------


@pytest.mark.unit
def test_omezarr_nd2_uses_remote_reader_not_bioimage(tmp_path, spy_nd2_reader, monkeypatch):
    """Test that a raw ND2 reaches OME-Zarr conversion through RemoteND2Reader."""
    pytest.importorskip("dask.array")
    from bfs2.postprocessing import omezarr_converter

    monkeypatch.setattr(omezarr_converter, "BioImage", _SpyBioImage, raising=False)

    darr, dims = omezarr_converter.bioimage_to_dask(str(tmp_path / "plate.nd2"))

    assert dims == ("t", "c", "z", "y", "x")
    assert darr.shape == (4, 2, 5, 4, 4)
    assert spy_nd2_reader.calls == [str(tmp_path / "plate.nd2")]


# --- presigned URLs: the extension is behind a query string ------------------
#
# `.endswith(".nd2")` is False for "https://host/plate.nd2?signature=...", so a
# presigned URL bypassed RemoteND2Reader and landed back on BioImage (or, in the
# OME-Zarr entry point, on tiff_to_dask). get_file_extension strips the query.

_SIGNED_ND2 = "https://example.com/bucket/plate.nd2?X-Amz-Signature=abc123&X-Amz-Expires=900"


@pytest.mark.unit
def test_omezarr_signed_nd2_url_still_uses_remote_reader(spy_nd2_reader, monkeypatch):
    """Test that a query string does not hide the .nd2 extension from OME-Zarr routing."""
    pytest.importorskip("dask.array")
    from bfs2.postprocessing import omezarr_converter

    monkeypatch.setattr(omezarr_converter, "BioImage", _SpyBioImage, raising=False)

    _darr, dims = omezarr_converter.bioimage_to_dask(_SIGNED_ND2)

    assert dims == ("t", "c", "z", "y", "x")
    assert spy_nd2_reader.calls == [_SIGNED_ND2]


@pytest.mark.unit
def test_channel_alignment_signed_nd2_url_still_uses_remote_reader(spy_nd2_reader, monkeypatch):
    """Test that channel alignment routes a presigned ND2 URL by its real extension."""
    from bfs2.preprocessing import channel_alignment

    fake_bioio = types.ModuleType("bioio")
    fake_bioio.BioImage = _SpyBioImage
    monkeypatch.setitem(sys.modules, "bioio", fake_bioio)

    volumes = channel_alignment.load_channels(_SIGNED_ND2, None)

    assert sorted(volumes) == ["EGFP", "mCherry"]
    assert spy_nd2_reader.calls == [_SIGNED_ND2]


# --- preprocessing: channel alignment ---------------------------------------


@pytest.mark.unit
def test_channel_alignment_local_nd2_uses_remote_reader(tmp_path, spy_nd2_reader, monkeypatch):
    """Test that a LOCAL ND2 bead file uses RemoteND2Reader, not just a remote one."""
    from bfs2.preprocessing import channel_alignment

    fake_bioio = types.ModuleType("bioio")
    fake_bioio.BioImage = _SpyBioImage
    monkeypatch.setitem(sys.modules, "bioio", fake_bioio)

    local_nd2 = str(tmp_path / "beads.nd2")
    volumes = channel_alignment.load_channels(local_nd2, None)

    assert sorted(volumes) == ["EGFP", "mCherry"]
    assert spy_nd2_reader.calls == [local_nd2]


# --- the silent degradations ------------------------------------------------


@pytest.mark.unit
def test_scene_indices_come_from_extract_metadata(monkeypatch):
    """Test that scene resolution reads metadata rather than opening BioImage.

    A raising BioImage used to leave this returning None, dropping the caller
    onto on-disk enumeration -- a wrong answer, not an error.
    """
    import logging

    from bfs2.io import metadata_extractor
    from bfs2.preprocessing import orchestrator

    monkeypatch.setattr(
        metadata_extractor,
        "extract_metadata",
        lambda path, *a, **kw: types.SimpleNamespace(n_scenes=7),
    )

    got = orchestrator._resolve_expected_scene_indices("all", "/data/plate.nd2", logging.getLogger(__name__))

    assert got == list(range(7))


@pytest.mark.unit
def test_denoise_all_channels_come_from_extract_metadata(monkeypatch, tmp_path):
    """Test that 'all' channels resolves from metadata instead of collapsing to [0].

    The old handler caught the reader error and denoised channel 0 only, which
    reports success while producing a partial result.
    """
    from bfs2.io import metadata_extractor
    from bfs2.preprocessing import denoise_parallel

    monkeypatch.setattr(
        metadata_extractor,
        "extract_metadata",
        lambda path, *a, **kw: types.SimpleNamespace(n_channels=4),
    )

    channels = denoise_parallel.resolve_channels_spec("all", str(tmp_path / "plate.nd2"))

    assert channels == [0, 1, 2, 3], "'all' collapsed to a subset; denoising would silently skip channels"


@pytest.mark.unit
def test_all_channels_resolves_for_czi_without_bioio(monkeypatch, tmp_path):
    """Test that channel discovery is not gated on bioio.

    extract_metadata reads ND2 through RemoteND2Reader and local / http(s) CZI
    through pylibczirw, neither of which needs bioio. Gating on it returned [0]
    and silently denoised one channel of a multi-channel file.
    """
    from bfs2.io import metadata_extractor
    from bfs2.preprocessing import denoise_parallel

    # raising=False so this pins the contract in both directions: it sets the
    # old module-level gate that made this branch return [0], and is a harmless
    # unused attribute now that no such gate exists.
    monkeypatch.setattr(denoise_parallel, "BIOIO_AVAILABLE", False, raising=False)
    monkeypatch.setattr(
        metadata_extractor,
        "extract_metadata",
        lambda path, *a, **kw: types.SimpleNamespace(n_channels=3),
    )

    channels = denoise_parallel.resolve_channels_spec("all", str(tmp_path / "plate.czi"))

    assert channels == [0, 1, 2], "a CZI's channels were dropped because bioio was absent"


# --- the use_nd2_reader_local escape hatch ----------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "opener", "expected"),
    [
        # A file nd2 opens: BioImage can read it, so the opt-out is honourable.
        ("nd2 opens the file", lambda path: None, True),
        # The unfinalized stub -- exactly what `nd2` raises on.
        (
            "unfinalized stub",
            lambda path: (_ for _ in ()).throw(NotImplementedError("We've never seen a file like this!")),
            False,
        ),
        # Any other failure means BioImage would fail too.
        ("unreadable path", lambda path: (_ for _ in ()).throw(OSError("no such file")), False),
    ],
)
def test_nd2_readable_by_bioio(name: str, opener, expected: bool, monkeypatch):
    """Test that readability is decided by actually opening the file with nd2."""
    from bfs2.io import remote_file_utils

    class _FakeND2File:
        def __init__(self, path):
            opener(path)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    fake_nd2 = types.ModuleType("nd2")
    fake_nd2.ND2File = _FakeND2File
    monkeypatch.setitem(sys.modules, "nd2", fake_nd2)

    assert remote_file_utils.nd2_readable_by_bioio("/data/plate.nd2") is expected, (
        f"{name}: expected readable={expected}. Answering True for a file nd2 cannot open "
        f"routes it to BioImage and fails a file RemoteND2Reader reads fine; answering "
        f"False for a healthy file silently overrides the user's opt-out."
    )


@pytest.mark.unit
def test_nd2_readable_by_bioio_is_false_without_the_nd2_package(monkeypatch):
    """Test that a missing nd2 package reads as unreadable, since BioImage needs it."""
    from bfs2.io import remote_file_utils

    monkeypatch.setitem(sys.modules, "nd2", None)

    assert remote_file_utils.nd2_readable_by_bioio("/data/plate.nd2") is False


# --- pItemValid -------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "item_valid", "declared", "expected"),
    [
        # The key NIS writes: a list of per-position flags.
        ("half the positions acquired", [1, 1, 0, 0], 4, 2),
        ("all acquired", [1, 1, 1, 1], 4, 4),
        # Some files store it as an indexed dict; sort by key, like `nd2` does.
        ("dict form", {"i0000000000": 1, "i0000000001": 0, "i0000000002": 1}, 3, 2),
        # `nd2` zips points against flags, so both lists stop at the shorter.
        ("flags shorter than the count", [1, 1], 4, 2),
        ("flags longer than the count", [1, 1, 1, 1, 1, 1], 3, 3),
        # Nothing to go on -> keep the declared count untouched.
        ("key absent", None, 5, 5),
        ("empty list", [], 5, 5),
        ("unexpected shape", "yes", 5, 5),
        # Every position invalid is not evidence to hide a file's data on; the
        # frame-count clamp (scenes_present_in_file) still trims it.
        ("all invalid", [0, 0, 0], 3, 3),
    ],
)
def test_count_valid_positions(name: str, item_valid, declared: int, expected: int):
    """Test that pItemValid trims the configured position count to the acquired one."""
    from bfs2.io.remote_file_utils import count_valid_positions

    got = count_valid_positions(item_valid, declared)

    assert got == expected, (
        f"{name}: pItemValid={item_valid!r} against {declared} declared position(s) gave "
        f"{got}, expected {expected}. Over-reporting offers scenes that hold no frames; "
        f"under-reporting hides data that is really there."
    )


# --- the sites the first pass missed --------------------------------------
#
# PR #667's first commit covered the stages the barcode repair exercised. A full
# sweep of every BioImage construction found more that can still receive a raw
# ND2: the features raw loader, both segmentation volume loaders, denoise's
# scene count, the CP3 runner, and the black-reference file paths.


@pytest.mark.unit
def test_features_raw_loader_uses_remote_reader(tmp_path, spy_nd2_reader, monkeypatch):
    """Test that the features single-file raw loader reads ND2 without BioImage."""
    from bfs2.features import image_utils

    monkeypatch.setattr(image_utils, "BioImage", _SpyBioImage)

    arr = image_utils.bio_load_zyx_from_single_file(str(tmp_path / "plate.nd2"), t=1, channel=1)

    assert arr.shape == (5, 4, 4)
    assert spy_nd2_reader.calls == [str(tmp_path / "plate.nd2")]


@pytest.mark.unit
@pytest.mark.parametrize(("t", "channel"), [(9, 0), (0, 9)])
def test_features_raw_loader_rejects_out_of_range_nd2_indices(t, channel, tmp_path, spy_nd2_reader):
    """Test that the ND2 branch range-checks T and C like the BioImage branch does."""
    from bfs2.features import image_utils

    with pytest.raises(IndexError):
        image_utils.bio_load_zyx_from_single_file(str(tmp_path / "plate.nd2"), t=t, channel=channel)


@pytest.mark.unit
def test_segmentation_load_volume_uses_remote_reader(tmp_path, spy_nd2_reader, monkeypatch):
    """Test that segmentation loads an ND2 volume through RemoteND2Reader."""
    from bfs2.segmentation import steps

    fake_bioio = types.ModuleType("bioio")
    fake_bioio.BioImage = _SpyBioImage
    monkeypatch.setitem(sys.modules, "bioio", fake_bioio)

    nd2 = tmp_path / "plate.nd2"
    nd2.write_bytes(b"")
    volume = steps.load_volume(nd2, channel_index=1)

    assert volume.data.shape == (5, 4, 4)
    assert volume.metadata["reader"] == "RemoteND2Reader"
    assert spy_nd2_reader.calls == [str(nd2)]


@pytest.mark.unit
def test_denoise_scene_indices_come_from_metadata(monkeypatch, tmp_path):
    """Test that denoise's 'all' scenes reads metadata instead of collapsing to [0]."""
    from bfs2.io import metadata_extractor
    from bfs2.preprocessing import denoise

    monkeypatch.setattr(
        metadata_extractor,
        "extract_metadata",
        lambda path, *a, **kw: types.SimpleNamespace(n_scenes=6),
    )

    assert denoise.get_scene_indices("all", str(tmp_path / "plate.nd2")) == [0, 1, 2, 3, 4, 5]


@pytest.mark.unit
def test_cp3_runner_reads_nd2_timepoints_with_remote_reader(tmp_path, spy_nd2_reader):
    """Test that the CP3 runner iterates ND2 timepoints without bioio."""
    runner = pytest.importorskip("bfs2.preprocessing.denoise_cp3_runner")

    reader = runner._open_nd2_reader(str(tmp_path / "plate.nd2"))

    assert isinstance(reader, _FakeND2Reader), "the CP3 runner did not select RemoteND2Reader"
    assert spy_nd2_reader.calls == [str(tmp_path / "plate.nd2")]


@pytest.mark.unit
def test_cp3_runner_falls_back_when_bfs2_is_absent(tmp_path, monkeypatch):
    """Test that the runner degrades to BioImage where bfs2 is not importable.

    It is spawned standalone in the CP3 conda env, which does not necessarily
    carry bfs2 -- the same reason its channel-token regex is duplicated rather
    than imported.
    """
    runner = pytest.importorskip("bfs2.preprocessing.denoise_cp3_runner")
    monkeypatch.setitem(sys.modules, "bfs2.io.remote_file_utils", None)

    assert runner._open_nd2_reader(str(tmp_path / "plate.nd2")) is None


@pytest.mark.unit
def test_cp3_runner_ignores_non_nd2_inputs(tmp_path, spy_nd2_reader):
    """Test that a CZI or TIFF still takes the BioImage path."""
    runner = pytest.importorskip("bfs2.preprocessing.denoise_cp3_runner")

    assert runner._open_nd2_reader(str(tmp_path / "plate.czi")) is None
    assert spy_nd2_reader.calls == []


@pytest.mark.unit
def test_br_channel_detection_does_not_open_the_file(tmp_path, monkeypatch):
    """Test that BR channel detection answers C0 without opening the ND2.

    It always returned "C0" regardless; the BioImage open was pure cost and
    failed the detection outright for an unfinalized file.
    """
    from bfs2.preprocessing import black_reference

    # A RECORDING spy, not a raising one: the enclosing handler swallows a raise
    # and still returns "C0", so only "was it constructed at all" discriminates.
    opened: list[str] = []

    class _RecordingBioImage:
        def __init__(self, path, *args, **kwargs):
            opened.append(str(path))

    fake_bioio = types.ModuleType("bioio")
    fake_bioio.BioImage = _RecordingBioImage
    monkeypatch.setitem(sys.modules, "bioio", fake_bioio)

    br = tmp_path / "sample_BR.nd2"
    br.write_bytes(b"")

    assert black_reference.read_channel_from_metadata(br) == "C0"
    assert opened == [], f"the ND2 was opened for an answer that never depended on it: {opened}"


@pytest.mark.unit
def test_nd2_metadata_falls_back_to_channel_labels(tmp_path, spy_nd2_reader, monkeypatch):
    """Test that unreadable rich metadata still yields channel labels.

    Objective, instrument and date die with the unfinalized record -- they live
    in ImageTextInfoLV!, which such a file does not carry. The channel names do
    not, and an empty result left the OME-Zarr's channels anonymous.
    """
    from bfs2.io import nd2_channel_metadata

    fake_nd2 = types.ModuleType("nd2")

    def _refuse(path):
        raise NotImplementedError("We've never seen a file like this! (loop_type=0)")

    fake_nd2.open = _refuse
    monkeypatch.setitem(sys.modules, "nd2", fake_nd2)

    acq = nd2_channel_metadata.extract_nd2_metadata(str(tmp_path / "plate.nd2"))

    assert [c.label for c in acq.channels] == ["EGFP", "mCherry"]
    assert acq.objective is None and acq.acquisition_date is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "tp_range", "expected"),
    [
        # No window: every timepoint the file holds, 1-based on the way out.
        ("all timepoints", None, [1, 2, 3, 4]),
        # tp_range is 1-based and inclusive, matching the CLI.
        ("inclusive window", (2, 3), [2, 3]),
        ("single timepoint", (1, 1), [1]),
        # Clamped to the file's real extent rather than raising or reading past it.
        ("window past the end", (3, 99), [3, 4]),
        ("window starting at 0", (0, 2), [1, 2]),
    ],
)
def test_cp3_nd2_timepoint_window(name, tp_range, expected, spy_nd2_reader):
    """Test that the CP3 ND2 iterator honours tp_range and clamps it to the file."""
    from bfs2.preprocessing.denoise_cp3_runner import _iter_nd2_timepoints

    reader = _FakeND2Reader("plate.nd2")  # T=4, C=2
    got = [
        t
        for t, _vol in _iter_nd2_timepoints(
            reader,
            ch=1,
            tp_range=tp_range,
            scene_index=0,
            matches_shard=lambda _t: True,
            in_task_set=lambda _c, _t: True,
        )
    ]

    assert got == expected, (
        f"{name}: tp_range={tp_range} over a 4-timepoint file yielded {got}, expected {expected}. "
        f"A wrong window denoises the wrong timepoints, or silently skips some."
    )


@pytest.mark.unit
def test_cp3_nd2_iteration_respects_sharding(spy_nd2_reader):
    """Test that the shard and task-set predicates still filter timepoints."""
    from bfs2.preprocessing.denoise_cp3_runner import _iter_nd2_timepoints

    reader = _FakeND2Reader("plate.nd2")
    odd_only = [
        t
        for t, _vol in _iter_nd2_timepoints(
            reader,
            ch=0,
            tp_range=None,
            scene_index=0,
            matches_shard=lambda t: t % 2 == 1,
            in_task_set=lambda _c, _t: True,
        )
    ]
    assert odd_only == [1, 3]

    none_claimed = list(
        _iter_nd2_timepoints(
            reader, ch=0, tp_range=None, scene_index=0, matches_shard=lambda _t: True, in_task_set=lambda _c, _t: False
        )
    )
    assert none_claimed == []


@pytest.mark.unit
def test_cp3_nd2_iteration_rejects_an_out_of_range_channel(spy_nd2_reader):
    """Test that an invalid channel raises instead of being remapped to C0.

    Silently denoising C0 in place of the requested channel writes plausible
    output under the wrong channel name.
    """
    from bfs2.preprocessing.denoise_cp3_runner import _iter_nd2_timepoints

    reader = _FakeND2Reader("plate.nd2")  # C=2

    with pytest.raises(Exception):  # noqa: B017 -- runner raises its own error type
        list(
            _iter_nd2_timepoints(
                reader,
                ch=7,
                tp_range=None,
                scene_index=0,
                matches_shard=lambda _t: True,
                in_task_set=lambda _c, _t: True,
            )
        )


@pytest.mark.unit
def test_cp3_nd2_iteration_reads_the_requested_channel_and_scene(spy_nd2_reader):
    """Test that the requested (c, s) reaches read_zstack, not a defaulted one."""
    from bfs2.preprocessing.denoise_cp3_runner import _iter_nd2_timepoints

    reader = _FakeND2Reader("plate.nd2")
    vols = [
        vol
        for _t, vol in _iter_nd2_timepoints(
            reader, ch=1, tp_range=(1, 2), scene_index=2, matches_shard=lambda _t: True, in_task_set=lambda _c, _t: True
        )
    ]

    assert reader.read_zstack_args == [{"t": 0, "c": 1, "s": 2}, {"t": 1, "c": 1, "s": 2}]
    assert all(v.dtype == np.float32 for v in vols), "CP3 expects float32 volumes"

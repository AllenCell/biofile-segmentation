"""Contact sheets: two-colour channel merge, larger tiles, JSON-named folder.

Exports previously rendered channel 0 only (a CAAX-only sheet even with two
channels loaded), used 96 px tiles that were hard to read, and named the output
folder after the annotation *template* ("mitotic_v1.0") — shared by every
annotation set built from it, so different sessions collided in one folder.
"""

from __future__ import annotations

import numpy as np
import pytest

from bfs2.visualization import contact_sheet as cs
from bfs2.visualization import contact_sheet_app as app
from bfs2.visualization.contact_sheet_app import annotation_set_name


def _two_channel_volume():
    """(C, Z, Y, X) with both channels INSIDE the mask, on opposite halves.

    Both must sit inside the object: build_object_panel masks the intensity to
    the object by default, so signal outside it is legitimately discarded and
    would make these tests assert on pixels that no longer exist.
    """
    vol = np.zeros((2, 4, 8, 8), dtype=np.float32)
    vol[0, 1:3, 2:6, 2:4] = 900.0  # ch0 -> left half of the mask
    vol[1, 1:3, 2:6, 4:6] = 900.0  # ch1 -> right half of the mask
    return vol


def _mask():
    mask = np.zeros((4, 8, 8), dtype=np.uint16)
    mask[1:3, 2:6, 2:6] = 5
    return mask


@pytest.mark.unit
def test_crop_to_object_keeps_the_channel_axis():
    """Test that a (C, Z, Y, X) intensity crops per channel, channel axis first."""
    crop = cs.crop_to_object(_two_channel_volume(), _mask(), object_id=5)

    assert crop is not None
    intensity_crop, mask_crop = crop
    assert intensity_crop.ndim == 4
    assert intensity_crop.shape[0] == 2
    assert intensity_crop.shape[1:] == mask_crop.shape


@pytest.mark.unit
def test_single_channel_crop_shape_is_unchanged():
    """Test that the 3D path still returns a volume matching the mask crop."""
    single = _two_channel_volume()[0]

    crop = cs.crop_to_object(single, _mask(), object_id=5)

    assert crop is not None
    assert crop[0].shape == crop[1].shape


@pytest.mark.unit
def test_two_channel_panel_shows_both_channels_in_distinct_colors():
    """Test that each channel contributes its own tint, not just channel 0.

    The bug: only channel 0 was rendered, so the second channel's signal was
    entirely absent from the sheet.
    """
    intensity = _two_channel_volume()
    mask_bool = _mask() == 5

    panel = cs.build_object_panel(intensity, mask_bool, thumb=32)

    # First of the three projections is xy.
    xy = panel[:, :32]
    cyan, magenta = cs.CHANNEL_RGB[0], cs.CHANNEL_RGB[1]
    has_cyan = ((xy[..., 1] > 60) & (xy[..., 2] > 60) & (xy[..., 0] < 60)).any()
    has_magenta = ((xy[..., 0] > 60) & (xy[..., 2] > 60) & (xy[..., 1] < 60)).any()
    assert has_cyan, f"no channel-0 tint {cyan} found in the panel"
    assert has_magenta, f"no channel-1 tint {magenta} found in the panel"


@pytest.mark.unit
def test_single_channel_panel_stays_grayscale():
    """Test that one channel still renders grey, so existing sheets look the same."""
    intensity = _two_channel_volume()[0]
    mask_bool = _mask() == 5

    panel = cs.build_object_panel(intensity, mask_bool, thumb=32)

    contour = np.array((255, 255, 0), dtype=np.uint8)
    body = ~np.all(panel == contour, axis=-1)
    r, g, b = panel[..., 0][body], panel[..., 1][body], panel[..., 2][body]
    assert np.array_equal(r, g) and np.array_equal(g, b), "non-contour pixels should be grey"


@pytest.mark.unit
def test_mask_contour_color_survives_the_merge():
    """Test that the contour stays its own colour, distinct from both channels."""
    panel = cs.build_object_panel(_two_channel_volume(), _mask() == 5, thumb=32)

    assert np.all(panel == np.array((255, 255, 0), dtype=np.uint8), axis=-1).any(), (
        "yellow mask contour missing from the merged panel"
    )


@pytest.mark.unit
def test_default_thumb_is_50_percent_larger_than_the_old_96px():
    """Test the tile size bump; cells were too small to read at 96 px."""
    assert cs.DEFAULT_THUMB == 144

    panel = cs.build_object_panel(_two_channel_volume()[0], _mask() == 5)

    assert panel.shape[0] == cs.DEFAULT_THUMB


@pytest.mark.unit
def test_annotation_set_name_uses_the_annotations_json_stem():
    """Test that the folder is named for the JSON, not the template."""

    class _State:
        save_path = "/data/proj/annotations/mitotic_run3_20260811.json"

    class _Manager:
        class template:
            name = "mitotic"
            version = "1.0"

    assert annotation_set_name(_State(), _Manager()) == "mitotic_run3_20260811"


@pytest.mark.unit
def test_annotation_set_name_falls_back_to_manager_save_path():
    """Test the manager's save_path is used when state has none."""

    class _State:
        save_path = None

    class _Manager:
        save_path = "/data/proj/annotations/session_b.json"

    assert annotation_set_name(_State(), _Manager()) == "session_b"


@pytest.mark.unit
def test_annotation_set_name_falls_back_to_template_without_a_path():
    """Test the old template naming still applies when no JSON path is known."""

    class _State:
        save_path = None

    class _Manager:
        save_path = None

        class template:
            name = "mitotic"
            version = "1.0"

    assert annotation_set_name(_State(), _Manager()) == "mitotic_v1.0"


@pytest.mark.unit
def test_channel_weights_damp_the_membrane_channel():
    """Test that channel 0 is damped so it can't bury the nuclei signal.

    At equal weight a saturated CAAX/membrane channel pushes every RGB
    component high where it overlaps the nucleus, so the nuclei render white
    instead of their own colour and the sheet is hard to review.
    """
    assert cs.CHANNEL_WEIGHTS[0] < cs.CHANNEL_WEIGHTS[1], "the membrane channel must be damped below the nuclei one"
    assert 0.0 < cs.CHANNEL_WEIGHTS[0] <= 1.0

    intensity = _two_channel_volume()
    mask_bool = _mask() == 5

    damped = cs.build_object_panel(intensity, mask_bool, thumb=32)
    equal = cs.build_object_panel(intensity, mask_bool, thumb=32, channel_weights=(1.0, 1.0))

    # Green isolates channel 0: cyan (0,255,255) carries it, magenta (255,0,255)
    # does not, so a drop in green is unambiguously channel 0 being damped.
    contour = np.array((255, 255, 0), dtype=np.uint8)
    body = ~np.all(equal == contour, axis=-1)
    assert damped[..., 1][body].mean() < equal[..., 1][body].mean(), "damping did not reduce channel 0's contribution"


@pytest.mark.unit
def test_channel_weights_leave_single_channel_rendering_untouched():
    """Test that the weights only apply to the multi-channel merge.

    A single-channel sheet is greyscale and must look exactly as it always has.
    """
    single = _two_channel_volume()[0]
    mask_bool = _mask() == 5

    default = cs.build_object_panel(single, mask_bool, thumb=32)
    reweighted = cs.build_object_panel(single, mask_bool, thumb=32, channel_weights=(0.1, 0.1))

    assert np.array_equal(default, reweighted)


def _crowded_field():
    """Two touching cells: cell 2 intrudes into cell 1's bounding box."""
    vol = np.zeros((6, 24, 24), dtype=np.float32)
    mask = np.zeros((6, 24, 24), dtype=np.uint16)
    mask[1:5, 4:12, 4:12] = 1
    mask[1:5, 12:20, 4:12] = 2
    vol[1:5, 4:12, 4:12] = 300.0  # target, modest signal
    vol[1:5, 12:20, 4:12] = 4000.0  # neighbour, blazing
    return vol, mask


@pytest.mark.unit
def test_mip_excludes_neighbouring_objects_from_the_crop():
    """Test that the projection contains only the requested object.

    A bounding-box crop in a confluent field catches slabs of its neighbours,
    and projected through Z those can outshine the cell being reviewed.
    """
    vol, mask = _crowded_field()
    crop = cs.crop_to_object(vol, mask, object_id=1)
    assert crop is not None

    masked = cs.build_object_panel(crop[0], crop[1], thumb=32, mask_to_object=True)
    unmasked = cs.build_object_panel(crop[0], crop[1], thumb=32, mask_to_object=False)

    assert not np.array_equal(masked, unmasked), "masking made no difference on an intruding neighbour"


@pytest.mark.unit
def test_masked_mip_does_not_let_a_bright_neighbour_set_the_contrast():
    """Test that the target keeps its dynamic range beside a brighter neighbour.

    Sharing the stretch with a 13x brighter neighbour crushes the target to
    near-black, which is exactly the unreadable-sheet complaint.
    """
    vol, mask = _crowded_field()
    crop = cs.crop_to_object(vol, mask, object_id=1)
    assert crop is not None

    target_xy = crop[1].any(axis=0)  # the object's own footprint in xy

    masked = cs.build_object_panel(crop[0], crop[1], thumb=target_xy.shape[0], mask_to_object=True)
    unmasked = cs.build_object_panel(crop[0], crop[1], thumb=target_xy.shape[0], mask_to_object=False)

    contour = np.array((255, 255, 0), dtype=np.uint8)
    xy_masked = masked[:, : target_xy.shape[1]]
    xy_unmasked = unmasked[:, : target_xy.shape[1]]
    interior = target_xy & ~np.all(xy_masked == contour, axis=-1) & ~np.all(xy_unmasked == contour, axis=-1)
    assert interior.any(), "test fixture produced no interior pixels to compare"

    assert xy_masked[interior].mean() > xy_unmasked[interior].mean(), (
        "masking should raise the target's rendered brightness, not lower it"
    )


@pytest.mark.unit
def test_normalize_to_uint8_can_scope_percentiles_to_a_footprint():
    """Test that `where` sets the stretch from the object, not the background."""
    img = np.zeros((10, 10), dtype=np.float32)
    # A gradient, not a flat patch: percentiles over a uniform object collapse
    # (hi <= lo) and fall back to the full-image range, testing nothing.
    img[2:5, 2:5] = np.linspace(80.0, 120.0, 9).reshape(3, 3)
    img[7:9, 7:9] = 5000.0  # bright junk elsewhere
    footprint = np.zeros((10, 10), dtype=bool)
    footprint[2:5, 2:5] = True

    scoped = cs.normalize_to_uint8(img, where=footprint)
    unscoped = cs.normalize_to_uint8(img)

    assert scoped[2:5, 2:5].mean() > unscoped[2:5, 2:5].mean()


@pytest.mark.unit
def test_normalize_to_uint8_ignores_an_empty_footprint():
    """Test the degenerate case: an empty mask must not divide by nothing."""
    img = np.arange(100, dtype=np.float32).reshape(10, 10)

    out = cs.normalize_to_uint8(img, where=np.zeros((10, 10), dtype=bool))

    assert out.shape == img.shape
    assert out.max() > 0, "an empty footprint should fall back to the full image"


@pytest.mark.unit
def test_export_contact_sheets_masks_to_the_object_by_default(tmp_path):
    """Test that the orchestrator opts into object-scoped projections.

    build_object_panel defaults to OFF so whole-volume callers (track movies
    render with a deliberately empty mask) keep working; contact sheets are
    the caller that wants it on.
    """
    vol, mask = _crowded_field()
    records = [cs.ObjectRecord(scene_id="S1", object_id=1, timepoint=1, annotation_class="mitotic")]

    seen = {}
    real_panel = cs.build_object_panel

    def spy(*args, **kwargs):
        seen["mask_to_object"] = kwargs.get("mask_to_object")
        return real_panel(*args, **kwargs)

    cs.build_object_panel = spy  # type: ignore[assignment]
    try:
        cs.export_contact_sheets(records, lambda s, t: (vol, mask), tmp_path, "v1", grid=(1, 1))
    finally:
        cs.build_object_panel = real_panel  # type: ignore[assignment]

    assert seen["mask_to_object"] is True


@pytest.mark.unit
def test_empty_mask_does_not_blank_the_panel():
    """Test the whole-volume case: an empty mask must not mask everything away.

    track_movie renders a whole volume by passing an all-zero mask purely to
    suppress the contour; masking to that would render solid black.
    """
    # Non-flat: normalize_to_uint8 returns zeros for a constant image by
    # design, which would make this pass/fail for the wrong reason.
    vol = np.linspace(100.0, 900.0, 4 * 8 * 8, dtype=np.float32).reshape(4, 8, 8)
    empty = np.zeros((4, 8, 8), dtype=np.uint8)

    panel = cs.build_object_panel(vol, empty, thumb=16, mask_to_object=True)

    assert int(panel.sum()) > 0, "an empty mask blanked the panel"


@pytest.mark.unit
def test_a_missing_channel_does_not_shift_the_others(monkeypatch):
    """Test that channel index survives a channel failing to load.

    The stack index IS the channel index downstream — it picks the tint — so
    dropping a missing channel would render channel 1 in channel 0's colour
    and mislabel which marker is which.
    """
    from bfs2.visualization import contact_sheet_app as app

    volume = np.ones((3, 4, 4), dtype=np.uint16)
    # Channel 0 fails to load; channels 1 and 2 are fine.
    loaded = {0: None, 1: volume, 2: volume * 2}

    def _fake_timepoint(obj, t):
        # Image channels are passed as their int index by the stub loader
        # below; the mask arrives as the array itself.
        return loaded[obj] if isinstance(obj, int) else obj

    monkeypatch.setattr(app, "_to_numpy_timepoint", _fake_timepoint)

    class _State:
        zarr_raw_dir = raw_dir = "raw"
        zarr_mask_dir = mask_dir = "mask"
        source_type = "tif"
        image_channels = mask_channels = None
        voxel_size = (0.5, 0.16, 0.16)

    monkeypatch.setattr(
        "bfs2.visualization.napari_viewer.load_position_data_auto",
        lambda **kw: {c: (c, volume) for c in (0, 1, 2)},
    )
    provider = app.make_volume_provider(_State())
    intensity, _mask, _overlay, *_channels = provider("S1", 1)

    assert intensity is not None
    assert intensity.shape[0] == 3, "a missing channel collapsed the stack"
    assert not intensity[0].any(), "channel 0 should be a zero-filled placeholder"
    assert intensity[1].max() == 1, "channel 1 moved out of its slot"
    assert intensity[2].max() == 2, "channel 2 moved out of its slot"


# --- non-contiguous channel sets ------------------------------------------
#
# `img_objs` was a positional list over the discovered channels, so a set like
# {0, 2} became positions [0, 1] and channel 2 was drawn with channel 1's
# tint. Zero-padding fixed only the case where a listed channel failed to
# load, not one absent from the set entirely.


@pytest.mark.unit
def test_a_gap_in_the_channel_numbers_does_not_shift_the_tints(monkeypatch):
    import numpy as np

    from bfs2.visualization import contact_sheet_app as app

    volume = np.zeros((2, 4, 4), dtype=np.uint16)
    volume[0, 1:3, 1:3] = 1
    loaded = {0: np.full((2, 4, 4), 10, dtype=np.uint16), 2: np.full((2, 4, 4), 20, dtype=np.uint16)}

    def _fake_timepoint(obj, t):
        return loaded[obj] if isinstance(obj, int) else obj

    monkeypatch.setattr(app, "_to_numpy_timepoint", _fake_timepoint)

    class _State:
        zarr_raw_dir = raw_dir = "raw"
        zarr_mask_dir = mask_dir = "mask"
        source_type = "tif"
        image_channels = mask_channels = None
        voxel_size = (0.5, 0.16, 0.16)

    # Channels 0 and 2 exist; there is no channel 1 at all.
    monkeypatch.setattr(
        "bfs2.visualization.napari_viewer.load_position_data_auto",
        lambda **kw: {c: (c, volume) for c in (0, 2)},
    )
    provider = app.make_volume_provider(_State())
    intensity, _mask, _overlay, *_channels = provider("S1", 1)

    assert intensity is not None
    assert intensity.shape[0] == 3, "channel 2 must sit at index 2, not be renumbered to 1"
    assert intensity[0].max() == 10
    assert not intensity[1].any(), "the absent channel is a blank placeholder"
    assert intensity[2].max() == 20, "channel 2 keeps its data and therefore its tint"


class _SlowChannel:
    """A (T, Z, Y, X) stand-in whose read blocks until every channel joins it.

    The barrier is the assertion: if the channels were read one after another
    the first would wait for peers that cannot arrive, and the test times out
    rather than passing slowly.
    """

    def __init__(self, value, barrier):
        self._value = value
        self._barrier = barrier
        self.shape = (1, 1, 2, 2)

    def __getitem__(self, t_idx):
        self._barrier.wait(timeout=10)
        return np.full((1, 2, 2), self._value, dtype=np.float32)


@pytest.mark.unit
def test_the_channels_of_one_timepoint_are_read_concurrently(monkeypatch):
    import threading

    barrier = threading.Barrier(3)
    channel_data = {c: (_SlowChannel(c, barrier), None) for c in (0, 1, 2)}
    vis_state = _vis_state_loading(monkeypatch, channel_data)

    intensity, _mask, _overlay, *_channels = app.make_volume_provider(vis_state)("Pos0", 1)

    # Channel index is the stack index, which is what picks the tint.
    assert intensity is not None
    assert [float(intensity[c].max()) for c in range(3)] == [0.0, 1.0, 2.0]


@pytest.mark.unit
def test_one_unreadable_channel_does_not_lose_the_others(monkeypatch):
    """A raising channel must leave a gap, not shift its neighbours along."""

    class _Broken:
        shape = (1, 1, 2, 2)

        def __getitem__(self, t_idx):
            raise OSError("chunk is corrupt")

    channel_data = {
        0: (_ArrayChannel(5.0), None),
        1: (_Broken(), None),
        2: (_ArrayChannel(7.0), None),
    }
    intensity, _mask, _overlay, *_channels = app.make_volume_provider(_vis_state_loading(monkeypatch, channel_data))(
        "Pos0", 1
    )

    assert intensity is not None
    # Channel 1 is zeros, and channel 2 is still at index 2 rather than
    # sliding down into the gap and being drawn in channel 1's colour.
    assert [float(intensity[c].max()) for c in range(3)] == [5.0, 0.0, 7.0]


class _ArrayChannel:
    def __init__(self, value):
        self._value = value
        self.shape = (1, 1, 2, 2)

    def __getitem__(self, t_idx):
        return np.full((1, 2, 2), self._value, dtype=np.float32)


def _vis_state_loading(monkeypatch, channel_data):
    """A vis_state whose position loader returns ``channel_data`` verbatim.

    Patched through monkeypatch, not by assigning to the module: the provider
    imports load_position_data_auto lazily, so a bare assignment would outlive
    this test and hand every later one a fake loader.
    """
    from types import SimpleNamespace

    import bfs2.visualization.napari_viewer as napari_viewer

    monkeypatch.setattr(napari_viewer, "load_position_data_auto", lambda **kwargs: (channel_data, None))
    return SimpleNamespace(
        zarr_raw_dir="raw",
        zarr_mask_dir="mask",
        source_type="auto",
        image_channels=None,
        mask_channels=None,
        voxel_size=(0.5, 0.16, 0.16),
    )


@pytest.mark.unit
def test_the_provider_reports_which_channel_each_mask_came_from(monkeypatch):
    """The channel a mask was segmented from is the one its CNR is measured against."""
    mask = np.zeros((1, 1, 2, 2), dtype=np.int32)
    channel_data = {
        0: (_ArrayChannel(1.0), None),
        2: (_ArrayChannel(2.0), mask),
        3: (_ArrayChannel(3.0), mask),
    }
    *_volumes, mask_channel, overlay_channel = app.make_volume_provider(_vis_state_loading(monkeypatch, channel_data))(
        "Pos0", 1
    )
    assert (mask_channel, overlay_channel) == (2, 3)


@pytest.mark.unit
def test_the_provider_can_be_called_from_several_threads(monkeypatch):
    """The export reads volumes concurrently; a scene is still set up once."""
    from concurrent.futures import ThreadPoolExecutor

    import bfs2.visualization.napari_viewer as napari_viewer

    vis_state = _vis_state_loading(monkeypatch, {0: (_ArrayChannel(1.0), np.zeros((4, 1, 2, 2), np.int32))})
    loads = []
    real = napari_viewer.load_position_data_auto

    def counting(**kwargs):
        loads.append(kwargs["position"])
        return real(**kwargs)

    monkeypatch.setattr(napari_viewer, "load_position_data_auto", counting)
    provider = app.make_volume_provider(vis_state)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda t: provider("Pos0", t), [1, 2, 3, 4]))
    assert loads == ["Pos0"]
    assert all(r[1] is not None for r in results)

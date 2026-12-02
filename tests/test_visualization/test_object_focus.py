"""napari focus by object id (P1-13): the Data Viewer centres napari on one untracked object.

The dashboard sends ``object_id`` with no track ids; napari steps time and Z to the
label's centroid, centres the camera on it and selects it in the segmentation layer.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from bfs2.visualization import ipc
from bfs2.visualization.widgets import (
    VisualizationState,
    focus_object_label,
    label_centroid,
    segmentation_labels_layer,
)


class _Labels:
    """A napari Labels stand-in recording selected_label writes."""

    def __init__(self, name, data, scale=(1.0, 2.0, 0.5, 0.5), translate=(0.0, 0.0, 10.0, 0.0)):
        self.name = name
        self.data = data
        self.scale = scale
        self.translate = translate
        self.multiscale = False
        self.show_selected_label = False
        self.writes: list[int] = []
        self._selected = 1

    @property
    def selected_label(self):
        return self._selected

    @selected_label.setter
    def selected_label(self, value):
        self._selected = int(value)
        self.writes.append(int(value))


class _Image:
    def __init__(self, name):
        self.name = name


def _viewer(layers, ndim=4, ndisplay=2):
    return types.SimpleNamespace(
        layers=layers,
        dims=types.SimpleNamespace(current_step=(0,) * ndim, ndisplay=ndisplay),
        camera=types.SimpleNamespace(center=(0.0, 0.0), zoom=1.0),
    )


def _stack():
    """(T=2, Z=4, Y=6, X=6) labels: object 7 at t=1 spans z 2-3, y 1-3, x 4."""
    data = np.zeros((2, 4, 6, 6), dtype=np.uint16)
    data[1, 2:4, 1:4, 4] = 7
    data[0, 0, 0, 0] = 7
    return data


@pytest.mark.unit
def test_label_centroid_is_the_mean_voxel_of_the_label():
    vol = _stack()[1]
    assert label_centroid(vol, 7) == (2.5, 2.0, 4.0)
    assert label_centroid(np.array([[0, 3], [3, 0]]), 3) == (0.5, 0.5)
    assert label_centroid(vol, 99) is None
    assert label_centroid(np.zeros((0, 0)), 1) is None
    assert label_centroid(np.zeros(5), 1) is None


@pytest.mark.unit
def test_segmentation_labels_layer_skips_tracked_and_image_layers():
    masks = _Labels("S0 masks", _stack())
    viewer = _viewer([_Image("S0 raw"), _Labels("S0 tracked", _stack()), masks])
    assert segmentation_labels_layer(viewer) is masks
    assert segmentation_labels_layer(_viewer([_Labels("S0 tracked", _stack())])) is None
    # A segmentation folder named "untracked" never makes a masks layer look tracked.
    assert segmentation_labels_layer(_viewer([_Labels("S0 Crop masks", _stack())])).name == "S0 Crop masks"


@pytest.mark.unit
def test_focus_object_label_steps_time_and_z_centres_and_selects():
    masks = _Labels("S0 masks", _stack())
    state = VisualizationState()
    state.viewer = _viewer([masks])
    # The dashboard's timepoint is 1-based: 2 is frame index 1.
    assert focus_object_label(state, 7, 2, zoom=True, zoom_level=6.0) is True
    assert state.viewer.dims.current_step == (1, 2, 0, 0)  # Z rounded from 2.5 (banker's)
    # World = data * scale + translate, last two axes in 2-D display.
    assert state.viewer.camera.center == (2.0 * 0.5 + 10.0, 4.0 * 0.5 + 0.0)
    assert state.viewer.camera.zoom == 6.0
    assert masks.show_selected_label is True and masks.selected_label == 7
    # A repeat focus bounces through the background so napari re-emits the event.
    assert focus_object_label(state, 7, 2, zoom=False) is True
    assert masks.writes[-2:] == [0, 7]


@pytest.mark.unit
def test_focus_object_label_centres_in_3d_with_every_axis():
    masks = _Labels("S0 masks", _stack())
    state = VisualizationState()
    state.viewer = _viewer([masks], ndisplay=3)
    assert focus_object_label(state, 7, 2) is True
    assert state.viewer.camera.center == (2.5 * 2.0, 2.0 * 0.5 + 10.0, 4.0 * 0.5)


@pytest.mark.unit
def test_focus_object_label_reads_numpy_scale_and_translate():
    """napari's layer.scale/translate are numpy arrays; ``array or ()`` raised before the camera moved."""
    masks = _Labels("S0 masks", _stack(), scale=np.array([1.0, 2.0, 0.5, 0.5]), translate=np.array([0.0, 0, 10, 0]))
    state = VisualizationState()
    state.viewer = _viewer([masks])
    assert focus_object_label(state, 7, 2, zoom_level=6.0) is True
    assert state.viewer.camera.center == (2.0 * 0.5 + 10.0, 4.0 * 0.5 + 0.0)
    assert state.viewer.camera.zoom == 6.0 and masks.selected_label == 7


@pytest.mark.unit
def test_focus_object_label_without_a_transform_uses_unit_scale_and_no_offset():
    masks = _Labels("S0 masks", _stack(), scale=None, translate=None)
    state = VisualizationState()
    state.viewer = _viewer([masks])
    assert focus_object_label(state, 7, 2) is True
    assert state.viewer.camera.center == (2.0, 4.0)


@pytest.mark.unit
def test_focus_object_label_on_a_2d_timelapse():
    data = np.zeros((3, 5, 5), dtype=np.uint16)
    data[2, 1, 3] = 4
    masks = _Labels("S0 masks", data, scale=(1.0, 0.3, 0.3), translate=(0.0, 0.0, 0.0))
    state = VisualizationState()
    state.viewer = _viewer([masks], ndim=3)
    assert focus_object_label(state, 4, 3) is True
    assert state.viewer.dims.current_step == (2, 0, 0)
    assert state.viewer.camera.center == pytest.approx((0.3, 0.9))


@pytest.mark.unit
@pytest.mark.parametrize(("layers", "oid", "tp"), [([], 7, 2), (["masks"], 99, 2), (["masks"], 7, 9)])
def test_focus_object_label_refuses_what_it_cannot_find(layers, oid, tp):
    state = VisualizationState()
    state.viewer = _viewer([_Labels("S0 masks", _stack()) for _ in layers])
    assert focus_object_label(state, oid, tp) is False
    assert state.viewer.dims.current_step == (0, 0, 0, 0)


@pytest.mark.unit
def test_napari_command_carries_the_object_id(tmp_path):
    ipc.write_napari_command(tmp_path, "s", track_ids=[], position="S2", timepoint=1, zoom=True, object_id=12)
    command = ipc.read_command(tmp_path, "s", "napari")
    assert (command["track_ids"], command["object_id"], command["position"]) == ([], 12, "S2")


@pytest.mark.unit
def test_the_napari_poll_loop_focuses_an_object_only_command(tmp_path, monkeypatch):
    """Run the generated poll loop against fake viewer/state objects (Qt timer stubbed)."""

    class _Timer:
        def __init__(self):
            self.timeout = types.SimpleNamespace(connect=lambda fn: None)

        def start(self, _ms):
            return None

    qtpy = types.ModuleType("qtpy")
    qtcore = types.ModuleType("qtpy.QtCore")
    qtcore.QTimer = _Timer  # type: ignore[attr-defined]
    qtpy.QtCore = qtcore  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qtpy", qtpy)
    monkeypatch.setitem(sys.modules, "qtpy.QtCore", qtcore)

    session = ipc.ipc_dir(tmp_path, "s")
    masks = _Labels("S0 masks", _stack())
    state = VisualizationState()
    state.viewer = _viewer([masks])
    namespace = {"viewer": state.viewer, "state": state}
    exec(compile(ipc.napari_poll_source(str(session)), "<poll>", "exec"), namespace)  # noqa: S102

    ipc.write_napari_command(tmp_path, "s", track_ids=[], timepoint=2, zoom=True, select_cell=True, object_id=7)
    namespace["_bfs_poll_commands"]()
    assert masks.selected_label == 7 and state.viewer.dims.current_step[:2] == (1, 2)
    assert state.viewer.camera.zoom == 8.0
    # napari stays alive for the dashboard: the loop beats.
    assert ipc.read_heartbeat(tmp_path, "s", "napari") is not None

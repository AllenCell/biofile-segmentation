"""The order of operations that puts one object on screen in 3D.

Every step here is individually plausible and the wrong order fails *silently*:
a 3D set during a scene load is reverted, a Z set before the timepoint lands on
the wrong volume, and a labels layer left at its default selection renders some
other cell's nucleus beside the one under review.

Driven against a recording double, so the sequence is asserted with no napari,
no Qt and no GPU — which is also the only way CI can check it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bfs2.visualization.inspection_viewer import TIME_AXIS, focus_object_in_3d


class FakeDims:
    def __init__(self, ndisplay=2):
        self._ndisplay = ndisplay
        self.calls: list[tuple[str, object]] = []

    @property
    def ndisplay(self):
        return self._ndisplay

    @ndisplay.setter
    def ndisplay(self, value):
        self._ndisplay = int(value)
        self.calls.append(("ndisplay", int(value)))

    def set_current_step(self, axis, value):
        self.calls.append((f"step{axis}", int(value)))


class FakeViewer:
    def __init__(self, ndisplay=2):
        self.dims = FakeDims(ndisplay)


class FakeLayer:
    def __init__(self, name="mask"):
        self.name = name
        self.selected_label = 1
        self.show_selected_label = False


def _volume():
    """(Z, Y, X) with label 7 centred on z=3 and label 9 on z=1."""
    volume = np.zeros((6, 8, 8), dtype=np.int32)
    volume[3, 2:4, 2:4] = 7
    volume[1, 5:7, 5:7] = 9
    return volume


@pytest.mark.unit
class TestFocusOrder:
    def test_the_timepoint_is_set_before_z(self):
        """Z is meaningless until the right volume is displayed."""
        viewer, layers = FakeViewer(), [FakeLayer()]
        focus_object_in_3d(viewer, layers, object_id=7, storage_timepoint=5, volume_for_z=_volume())

        steps = [name for name, _ in viewer.dims.calls if name.startswith("step")]
        assert steps.index(f"step{TIME_AXIS}") < steps.index("step1")

    def test_the_timepoint_is_converted_to_a_zero_based_index(self):
        """Storage timepoints are 1-based everywhere; napari dims are 0-based."""
        viewer = FakeViewer()
        focus_object_in_3d(viewer, [FakeLayer()], object_id=7, storage_timepoint=5)
        assert (f"step{TIME_AXIS}", 4) in viewer.dims.calls

    def test_timepoint_one_does_not_go_negative(self):
        viewer = FakeViewer()
        focus_object_in_3d(viewer, [FakeLayer()], object_id=7, storage_timepoint=1)
        assert (f"step{TIME_AXIS}", 0) in viewer.dims.calls

    def test_ndisplay_is_set_before_the_isolation_decision(self):
        """Isolation reads ndisplay back, so a stale 2D would leave it un-isolated."""
        viewer, layers = FakeViewer(ndisplay=2), [FakeLayer()]
        result = focus_object_in_3d(viewer, layers, object_id=7, storage_timepoint=1)
        assert ("ndisplay", 3) in viewer.dims.calls
        assert result["isolated"] is True
        assert layers[0].show_selected_label is True

    def test_every_labels_layer_is_pointed_at_the_object(self):
        """A layer left at its default renders another cell's nucleus beside this one."""
        layers = [FakeLayer("cells"), FakeLayer("nuclei")]
        result = focus_object_in_3d(FakeViewer(), layers, object_id=7, storage_timepoint=1)
        assert [layer.selected_label for layer in layers] == [7, 7]
        assert result["layers_selected"] == 2

    def test_every_labels_layer_is_isolated(self):
        """Isolating one of a pair leaves the other's full field occluding it."""
        layers = [FakeLayer("cells"), FakeLayer("nuclei")]
        focus_object_in_3d(FakeViewer(), layers, object_id=7, storage_timepoint=1)
        assert all(layer.show_selected_label for layer in layers)

    def test_z_lands_on_the_object_centre(self):
        viewer = FakeViewer()
        result = focus_object_in_3d(viewer, [FakeLayer()], object_id=7, storage_timepoint=1, volume_for_z=_volume())
        assert result["z_set"] == 3
        assert ("step1", 3) in viewer.dims.calls

    def test_a_different_object_gets_a_different_z(self):
        result = focus_object_in_3d(
            FakeViewer(), [FakeLayer()], object_id=9, storage_timepoint=1, volume_for_z=_volume()
        )
        assert result["z_set"] == 1

    def test_an_absent_object_leaves_z_alone(self):
        """Better the current slice than a jump to zero for an object not there."""
        viewer = FakeViewer()
        result = focus_object_in_3d(viewer, [FakeLayer()], object_id=99, storage_timepoint=1, volume_for_z=_volume())
        assert result["z_set"] is None
        assert not any(name == "step1" for name, _ in viewer.dims.calls)

    def test_no_volume_skips_z_without_failing(self):
        result = focus_object_in_3d(FakeViewer(), [FakeLayer()], object_id=7, storage_timepoint=1)
        assert result["z_set"] is None
        assert result["layers_selected"] == 1


@pytest.mark.unit
class TestTwoDimensionalMode:
    def test_2d_does_not_isolate(self):
        """In 2D isolating hides every other mask and the next object is unfindable."""
        layers = [FakeLayer()]
        result = focus_object_in_3d(FakeViewer(), layers, object_id=7, storage_timepoint=1, ndisplay=2)
        assert result["isolated"] is False
        assert layers[0].show_selected_label is False

    def test_2d_still_points_the_layers_at_the_object(self):
        """Colour marks the selection there, so the layer still needs to know."""
        layers = [FakeLayer()]
        focus_object_in_3d(FakeViewer(), layers, object_id=7, storage_timepoint=1, ndisplay=2)
        assert layers[0].selected_label == 7


@pytest.mark.unit
class TestRobustness:
    def test_a_viewer_that_cannot_set_dims_still_selects_the_layers(self):
        """A partly-usable viewer is better than an exception mid-review."""

        class Broken(FakeDims):
            def set_current_step(self, axis, value):
                raise RuntimeError("no dims")

        viewer = FakeViewer()
        viewer.dims = Broken()
        result = focus_object_in_3d(viewer, [FakeLayer()], object_id=7, storage_timepoint=3)
        assert result["timepoint_set"] is False
        assert result["layers_selected"] == 1

    def test_a_layer_that_refuses_selection_does_not_stop_the_others(self):
        # Standalone rather than a FakeLayer subclass: FakeLayer.__init__ assigns
        # selected_label, so an inherited read-only property raises during setup
        # and the test never reaches the code it is about.
        class Refuses:
            name = "bad"
            show_selected_label = False

            @property
            def selected_label(self):
                return 1

            @selected_label.setter
            def selected_label(self, value):
                raise RuntimeError("read only")

        layers = [Refuses(), FakeLayer("good")]
        result = focus_object_in_3d(FakeViewer(), layers, object_id=7, storage_timepoint=1)
        assert result["layers_selected"] == 1
        assert layers[1].selected_label == 7

    def test_no_layers_at_all_is_not_an_error(self):
        result = focus_object_in_3d(FakeViewer(), [], object_id=7, storage_timepoint=1)
        assert result["layers_selected"] == 0


@pytest.mark.unit
class TestInspectionViewerAvailability:
    def test_it_reports_why_it_is_unavailable(self):
        from bfs2.visualization.inspection_viewer import InspectionViewer

        viewer = InspectionViewer(raw_source=None, mask_source=None)
        assert not viewer.available
        assert "--raw_dir" in viewer.unavailable_reason()

    def test_a_mask_source_alone_is_enough(self):
        from bfs2.visualization.inspection_viewer import InspectionViewer

        viewer = InspectionViewer(raw_source=None, mask_source="/data/masks")
        assert viewer.available
        assert viewer.unavailable_reason() == ""

    def test_showing_without_a_source_raises_rather_than_opening_an_empty_viewer(self):
        from bfs2.visualization.inspection_viewer import InspectionViewer

        with pytest.raises(RuntimeError, match="--raw_dir"):
            InspectionViewer(raw_source=None, mask_source=None).show("P1", 1, 1)


@pytest.mark.unit
class TestVolumeRendering:
    """3D has to read as a volume, or opening it answers nothing."""

    def test_it_sets_attenuated_mip_and_resets_contrast(self):
        from bfs2.visualization.inspection_viewer import _configure_volume_rendering

        class Layer:
            name = "ch0"
            rendering = "mip"
            reset_called = False

            def reset_contrast_limits(self):
                self.reset_called = True

        layer = Layer()
        _configure_volume_rendering(layer)
        # napari's default `mip` has no depth falloff, so a stack renders flat and
        # near/far structure — the reason for opening 3D — is lost.
        assert layer.rendering == "attenuated_mip"
        assert layer.reset_called

    def test_a_layer_that_refuses_is_not_fatal(self):
        """Rendering is cosmetic; the mask isolation still has to happen."""
        from bfs2.visualization.inspection_viewer import _configure_volume_rendering

        class Refuses:
            name = "bad"

            @property
            def rendering(self):
                return "mip"

            @rendering.setter
            def rendering(self, value):
                raise RuntimeError("read only")

            def reset_contrast_limits(self):
                raise RuntimeError("no data")

        _configure_volume_rendering(Refuses())  # must not raise

    def test_it_matches_what_the_rest_of_the_repo_uses(self):
        """napari_launch sets the same mode for the same reason; one convention."""
        source = (Path(__file__).resolve().parents[2] / "bfs2/visualization/napari_launch.py").read_text(
            encoding="utf-8"
        )
        assert 'rendering = "attenuated_mip"' in source


@pytest.mark.unit
class TestClassShortcutsInTheViewer:
    """Some objects can only be called in 3D, so the keys must work there."""

    def _viewer(self):
        from bfs2.visualization.inspection_viewer import InspectionViewer

        class FakeNapariViewer:
            def __init__(self):
                self.bound: dict[str, object] = {}

            def bind_key(self, key, handler, overwrite=False):
                self.bound[key] = handler

        inspector = InspectionViewer(raw_source=None, mask_source="/data/masks")
        inspector._viewer = FakeNapariViewer()
        return inspector

    def test_pressing_a_class_key_in_napari_calls_back(self):
        assigned = []
        inspector = self._viewer()
        inspector.set_class_shortcuts({"w": "prophase", "h": "metaphase"}, assigned.append)

        # Bindings are single-shot generators (napari 0.10 repeats plain callbacks):
        # napari calls them and advances once on press.
        next(inspector._viewer.bound["w"](inspector._viewer))
        assert assigned == ["prophase"]

    def test_every_template_key_is_bound(self):
        from bfs2.classification.annotations import AnnotationTemplate

        inspector = self._viewer()
        shortcuts = AnnotationTemplate().shortcuts
        inspector.set_class_shortcuts(shortcuts, lambda name: None)
        assert set(inspector._viewer.bound) == set(shortcuts)

    def test_a_handler_that_raises_does_not_wedge_the_viewer(self):
        inspector = self._viewer()

        def explode(_name):
            raise RuntimeError("session gone")

        inspector.set_class_shortcuts({"w": "prophase"}, explode)
        next(inspector._viewer.bound["w"](inspector._viewer))  # must not propagate

    def test_shortcuts_are_rebound_when_the_viewer_is_rebuilt(self):
        """A closed-and-reopened window must not silently lose its keys."""
        inspector = self._viewer()
        inspector.set_class_shortcuts({"w": "prophase"}, lambda name: None)

        rebuilt = type(inspector._viewer)()
        inspector._viewer = rebuilt
        inspector._bind_class_shortcuts()
        assert "w" in rebuilt.bound

    def test_no_shortcuts_binds_nothing(self):
        inspector = self._viewer()
        inspector.set_class_shortcuts({}, lambda name: None)
        assert inspector._viewer.bound == {}


@pytest.mark.unit
class TestEveryLabelsLayerIsIsolated:
    """One un-isolated Labels layer occludes everything behind it.

    Reported from real use: without "show selected" on BOTH masks the object
    under review is hidden behind the other mask's full field.
    """

    class _NapariLabels:
        """Stands in for napari.layers.Labels for the isinstance filter."""

        def __init__(self, name, **kwargs):
            self.name = name
            self.selected_label = 1
            self.show_selected_label = False
            self.kwargs = kwargs

    def _inspector(self, monkeypatch, layers):
        import sys
        import types

        from bfs2.visualization.inspection_viewer import InspectionViewer

        # A stand-in napari module whose Labels type is our fake, so
        # _all_labels_layers' isinstance filter works without importing napari.
        fake_napari = types.ModuleType("napari")
        fake_layers = types.ModuleType("napari.layers")
        fake_layers.Labels = TestEveryLabelsLayerIsIsolated._NapariLabels
        fake_napari.layers = fake_layers
        monkeypatch.setitem(sys.modules, "napari", fake_napari)
        monkeypatch.setitem(sys.modules, "napari.layers", fake_layers)

        class FakeViewer:
            # `window` is what _ensure_viewer probes to tell a live viewer from a
            # closed one; without it the double is treated as closed and rebuilt.
            window = object()

            def __init__(self):
                self.layers = list(layers)
                self.dims = FakeDims(3)

            def add_labels(self, data, name=None, **kwargs):
                new = TestEveryLabelsLayerIsIsolated._NapariLabels(name, **kwargs)
                self.layers.append(new)
                return new

        inspector = InspectionViewer(raw_source=None, mask_source="/data")
        inspector._viewer = FakeViewer()
        return inspector

    def test_it_finds_every_labels_layer_in_the_viewer(self, monkeypatch):
        layers = [self._NapariLabels("cells"), self._NapariLabels("nuclei")]
        inspector = self._inspector(monkeypatch, layers)
        assert len(inspector._all_labels_layers()) == 2

    def test_a_candidate_isolates_the_originals_too(self, monkeypatch):
        """The candidate is a THIRD labels layer; the other two must not occlude it."""
        from bfs2.segmentation.reseg_review import ResegProposal, ResegTarget
        from bfs2.segmentation.reseg_settings import ResegSettings

        cells, nuclei = self._NapariLabels("cells"), self._NapariLabels("nuclei")
        inspector = self._inspector(monkeypatch, [cells, nuclei])

        target = ResegTarget("P1", 1, 5, Path("m.tif"), Path("v.tif"), Path("o.tif"))
        proposal = ResegProposal(
            target=target,
            original=np.zeros((2, 2, 2), dtype=np.uint16),
            corrected=np.zeros((2, 2, 2), dtype=np.uint16),
            n_split=1,
            new_ids=[11, 12],
            settings=ResegSettings(),
        )
        inspector.show_candidate(proposal)

        assert cells.show_selected_label is True
        assert nuclei.show_selected_label is True
        candidate = inspector._viewer.layers[-1]
        assert candidate.show_selected_label is True
        assert candidate.selected_label == 11


@pytest.mark.unit
class TestBoundingBoxCropGeometry:
    """The pure arithmetic behind the crop layers.

    Reported from real use: in the whole volume the nuclei above and below the
    one under review sit in front of it along the viewing ray, so the object is
    on screen but unreadable.
    """

    def test_the_box_grows_by_the_padding(self):
        from bfs2.visualization.inspection_viewer import padded_bbox

        assert padded_bbox((10, 20, 30, 12, 24, 34), (100, 100, 100), (2, 8, 8)) == (
            8,
            12,
            22,
            14,
            32,
            42,
        )

    def test_it_is_clipped_to_the_volume(self):
        """An unclipped box slices past the end and silently returns less data."""
        from bfs2.visualization.inspection_viewer import padded_bbox

        assert padded_bbox((0, 0, 0, 3, 3, 3), (4, 4, 4), (2, 8, 8)) == (0, 0, 0, 4, 4, 4)

    def test_z_is_padded_least(self):
        """Padding Z generously puts back the very nuclei the crop removes."""
        from bfs2.visualization.inspection_viewer import DEFAULT_CROP_PADDING

        assert DEFAULT_CROP_PADDING[0] < DEFAULT_CROP_PADDING[1]

    def test_the_translate_is_in_world_units_not_voxels(self):
        """napari composes world = scale * data + translate.

        Handing it voxel indices floats the crop at a fraction of its true
        depth, inside the volume it was meant to sit exactly on top of.
        """
        from bfs2.visualization.inspection_viewer import crop_translate

        assert crop_translate((10, 20, 30, 12, 24, 34), (0.5, 0.16, 0.16)) == pytest.approx((5.0, 3.2, 4.8))

    def test_a_crop_is_sliced_before_it_is_computed(self):
        """Computing first would pull the whole timepoint into RAM."""
        from bfs2.visualization.inspection_viewer import crop_timepoint

        computed_shapes: list[tuple[int, ...]] = []

        class LazyFrame:
            def __init__(self, array):
                self._array = array

            def __getitem__(self, item):
                return LazyFrame(self._array[item])

            def compute(self):
                computed_shapes.append(self._array.shape)
                return self._array

        class LazyStack:
            def __init__(self, array):
                self._array = array

            def __getitem__(self, item):
                return LazyFrame(self._array[item])

        stack = LazyStack(np.arange(2 * 6 * 8 * 8, dtype=np.int32).reshape(2, 6, 8, 8))
        out = crop_timepoint(stack, 1, (1, 2, 3, 3, 5, 6))

        assert out.shape == (2, 3, 3)
        assert computed_shapes == [(2, 3, 3)], "the box must be sliced before compute, not after"


@pytest.mark.unit
class TestCropLayers:
    """The crop layers themselves, against a recording viewer."""

    class _Layer:
        def __init__(self, name, data=None, **kwargs):
            self.name = name
            self.data = data
            self.selected_label = 1
            self.show_selected_label = False
            self.kwargs = kwargs

    def _inspector(self, monkeypatch):
        import sys
        import types

        from bfs2.visualization.inspection_viewer import InspectionViewer

        fake_napari = types.ModuleType("napari")
        fake_layers = types.ModuleType("napari.layers")
        fake_layers.Labels = TestCropLayers._Layer
        fake_napari.layers = fake_layers
        monkeypatch.setitem(sys.modules, "napari", fake_napari)
        monkeypatch.setitem(sys.modules, "napari.layers", fake_layers)

        outer = self

        class FakeViewer:
            window = object()

            def __init__(self):
                self.layers = []
                self.dims = FakeDims(3)

            def add_image(self, data, name=None, **kwargs):
                layer = outer._Layer(name, data, **kwargs)
                self.layers.append(layer)
                return layer

            def add_labels(self, data, name=None, **kwargs):
                layer = outer._Layer(name, data, **kwargs)
                self.layers.append(layer)
                return layer

        inspector = InspectionViewer(raw_source="/data/raw", mask_source="/data/masks")
        inspector._viewer = FakeViewer()
        inspector._layer_scale = (1, 0.5, 0.16, 0.16)
        # A (T, Z, Y, X) stack whose label 7 occupies a known box at t=0.
        stack = np.zeros((1, 6, 16, 16), dtype=np.int32)
        stack[0, 2:4, 5:8, 6:10] = 7
        inspector._labels_layers = [outer._Layer("P1_C0 masks", stack)]
        inspector._image_layers = [outer._Layer("P1_C0 raw", stack.astype(np.uint16) * 100)]
        return inspector, stack[0]

    def test_it_adds_one_crop_per_source_layer(self, monkeypatch):
        inspector, volume = self._inspector(monkeypatch)
        crops = inspector._add_crop_layers(7, 0, volume)
        assert [c.name for c in crops] == ["P1_C0 raw crop", "P1_C0 masks crop"]

    def test_the_crop_is_the_bounding_box_not_the_volume(self, monkeypatch):
        inspector, volume = self._inspector(monkeypatch)
        crops = inspector._add_crop_layers(7, 0, volume, padding=(0, 0, 0))
        assert crops[1].data.shape == (2, 3, 4)

    def test_every_crop_blends_additively(self, monkeypatch):
        """Translucent layers hide each other; the point is comparing them."""
        inspector, volume = self._inspector(monkeypatch)
        crops = inspector._add_crop_layers(7, 0, volume)
        assert [c.kwargs.get("blending") for c in crops] == ["additive", "additive"]

    def test_the_crop_lands_where_it_was_cut_from(self, monkeypatch):
        inspector, volume = self._inspector(monkeypatch)
        crops = inspector._add_crop_layers(7, 0, volume, padding=(0, 0, 0))
        # z0=2, y0=5, x0=6 against a (0.5, 0.16, 0.16) voxel.
        assert crops[0].kwargs["translate"] == pytest.approx((1.0, 0.8, 0.96))
        assert crops[0].kwargs["scale"] == (0.5, 0.16, 0.16)

    def test_crops_are_replaced_not_accumulated(self, monkeypatch):
        """Clicking through a page would otherwise leave a layer per object."""
        inspector, volume = self._inspector(monkeypatch)
        inspector._add_crop_layers(7, 0, volume)
        inspector._add_crop_layers(7, 0, volume)
        assert len(inspector._viewer.layers) == 2
        assert len(inspector._crop_layers) == 2

    def test_an_absent_object_adds_no_crop_and_does_not_raise(self, monkeypatch):
        inspector, volume = self._inspector(monkeypatch)
        assert inspector._add_crop_layers(999, 0, volume) == []

    def test_a_crop_that_cannot_be_read_skips_only_that_layer(self, monkeypatch):
        """A broken image source must not cost the mask crop as well."""
        inspector, volume = self._inspector(monkeypatch)

        class Unreadable:
            def __getitem__(self, item):
                raise OSError("the file went away")

        inspector._image_layers[0].data = Unreadable()
        crops = inspector._add_crop_layers(7, 0, volume)
        assert [c.name for c in crops] == ["P1_C0 masks crop"]


@pytest.mark.unit
class TestLayerNamingParity:
    """Layer names must match the Classify and Visualize windows.

    Reported from real use: this window named its layers `ch0` / `mask ch0`
    while the annotator names the same data `<scene>_C0 <folder>` /
    `<scene>_C0 masks`, so nothing lined up between two windows a reviewer
    moves between constantly.
    """

    def _load(self, monkeypatch, **overrides):
        import sys
        import types

        from bfs2.visualization import napari_viewer
        from bfs2.visualization.inspection_viewer import InspectionViewer

        fake_napari = types.ModuleType("napari")
        fake_layers = types.ModuleType("napari.layers")
        fake_layers.Labels = TestCropLayers._Layer
        fake_napari.layers = fake_layers
        monkeypatch.setitem(sys.modules, "napari", fake_napari)
        monkeypatch.setitem(sys.modules, "napari.layers", fake_layers)

        calls: list[dict] = []

        def fake_add_image_layer(viewer, data, position, scale, **kwargs):
            calls.append({"kind": "image", "position": position, "scale": scale, **kwargs})
            return TestCropLayers._Layer(f"{position} {kwargs.get('layer_suffix')}", data)

        def fake_add_labels_layer(viewer, data, position, scale, **kwargs):
            calls.append({"kind": "labels", "position": position, "scale": scale, **kwargs})
            suffix = "tracked" if kwargs.get("is_tracked", True) else "masks"
            return TestCropLayers._Layer(f"{position} {suffix}", data)

        monkeypatch.setattr(napari_viewer, "add_image_layer", fake_add_image_layer)
        monkeypatch.setattr(napari_viewer, "add_labels_layer", fake_add_labels_layer)

        stack = np.zeros((1, 4, 8, 8), dtype=np.int32)
        monkeypatch.setattr(
            napari_viewer,
            "load_position_data_auto",
            lambda **_kw: ({0: (stack, stack, None, False)}, (0.5, 0.16, 0.16)),
        )

        class FakeViewer:
            window = object()

            def __init__(self):
                self.layers = _ClearableLayers()
                self.dims = FakeDims(3)

        inspector = InspectionViewer(raw_source="/data/Raw_Crop", mask_source="/data/masks", **overrides)
        inspector._viewer = FakeViewer()
        inspector._load_scene("P1")
        return calls

    def test_the_layers_are_built_by_the_same_helpers_the_annotator_uses(self, monkeypatch):
        calls = self._load(monkeypatch)
        assert [c["kind"] for c in calls] == ["image", "labels"]

    def test_the_image_name_carries_the_scene_channel_and_folder(self, monkeypatch):
        calls = self._load(monkeypatch)
        image = calls[0]
        assert image["position"] == "P1_C0"
        assert image["layer_suffix"] == "Raw_Crop"

    def test_the_mask_suffix_reads_masks_not_tracked(self, monkeypatch):
        """object_id indexes the segmented masks, so `tracked` would be a lie."""
        calls = self._load(monkeypatch)
        assert calls[1]["is_tracked"] is False

    def test_tracked_masks_are_named_tracked_like_they_are_in_the_annotator(self, monkeypatch):
        """Read from the loader, not assumed: the same data must get one name."""
        import sys
        import types

        from bfs2.visualization import napari_viewer
        from bfs2.visualization.inspection_viewer import InspectionViewer

        fake_napari = types.ModuleType("napari")
        fake_layers = types.ModuleType("napari.layers")
        fake_layers.Labels = TestCropLayers._Layer
        fake_napari.layers = fake_layers
        monkeypatch.setitem(sys.modules, "napari", fake_napari)
        monkeypatch.setitem(sys.modules, "napari.layers", fake_layers)

        seen: list[bool] = []
        monkeypatch.setattr(
            napari_viewer,
            "add_labels_layer",
            lambda _v, data, position, _s, **kw: seen.append(kw["is_tracked"]) or TestCropLayers._Layer(position, data),
        )
        stack = np.zeros((1, 4, 8, 8), dtype=np.int32)
        monkeypatch.setattr(
            napari_viewer,
            "load_position_data_auto",
            lambda **_kw: ({0: (None, stack, None, True)}, (0.5, 0.16, 0.16)),
        )

        class FakeViewer:
            window = object()

            def __init__(self):
                self.layers = _ClearableLayers()
                self.dims = FakeDims(3)

        inspector = InspectionViewer(raw_source=None, mask_source="/data/tracked")
        inspector._viewer = FakeViewer()
        inspector._load_scene("P1")

        assert seen == [True]

    def test_every_scene_layer_blends_additively(self, monkeypatch):
        calls = self._load(monkeypatch)
        assert [c["blending"] for c in calls] == ["additive", "additive"]


class _ClearableLayers(list):
    """A layer list that answers `.clear()` the way napari's does."""

    def clear(self):
        del self[:]


@pytest.mark.unit
class TestCropsAreIsolatedToo:
    """A crop added after focusing keeps showing its whole field.

    Which is precisely the occlusion the crop was added to remove, so the
    feature would look broken while every individual piece worked.
    """

    def _inspector(self, monkeypatch):
        import sys
        import types

        from bfs2.visualization import napari_viewer
        from bfs2.visualization.inspection_viewer import InspectionViewer

        fake_napari = types.ModuleType("napari")
        fake_layers = types.ModuleType("napari.layers")
        fake_layers.Labels = TestCropLayers._Layer
        fake_napari.layers = fake_layers
        monkeypatch.setitem(sys.modules, "napari", fake_napari)
        monkeypatch.setitem(sys.modules, "napari.layers", fake_layers)

        stack = np.zeros((1, 6, 16, 16), dtype=np.int32)
        stack[0, 2:4, 5:8, 6:10] = 7

        class FakeViewer:
            window = object()

            def __init__(self):
                self.layers = _ClearableLayers()
                self.dims = FakeDims(3)

            def add_image(self, data, name=None, **kwargs):
                layer = TestCropLayers._Layer(name, data, **kwargs)
                self.layers.append(layer)
                return layer

            def add_labels(self, data, name=None, **kwargs):
                layer = TestCropLayers._Layer(name, data, **kwargs)
                self.layers.append(layer)
                return layer

        viewer = FakeViewer()

        def fake_add_image_layer(_v, data, position, _scale, **kwargs):
            return viewer.add_image(data, name=f"{position} {kwargs.get('layer_suffix')}")

        def fake_add_labels_layer(_v, data, position, _scale, **kwargs):
            return viewer.add_labels(data, name=f"{position} masks")

        monkeypatch.setattr(napari_viewer, "add_image_layer", fake_add_image_layer)
        monkeypatch.setattr(napari_viewer, "add_labels_layer", fake_add_labels_layer)
        monkeypatch.setattr(
            napari_viewer,
            "load_position_data_auto",
            lambda **_kw: ({0: (stack, stack, None, False)}, (0.5, 0.16, 0.16)),
        )

        inspector = InspectionViewer(raw_source="/data/raw", mask_source="/data/masks")
        inspector._viewer = viewer
        return inspector

    def test_the_crop_mask_is_isolated_like_every_other_labels_layer(self, monkeypatch):
        inspector = self._inspector(monkeypatch)
        inspector.show("P1", 7, storage_timepoint=1, crop=True)

        crop_masks = [layer for layer in inspector._viewer.layers if layer.name.endswith("masks crop")]
        assert crop_masks, "no crop mask layer was added"
        assert crop_masks[0].show_selected_label is True
        assert crop_masks[0].selected_label == 7

    def test_the_result_reports_how_many_crops_were_added(self, monkeypatch):
        inspector = self._inspector(monkeypatch)
        result = inspector.show("P1", 7, storage_timepoint=1, crop=True)
        assert result["crop_layers"] == 2

    def test_crop_off_adds_nothing_and_clears_a_previous_crop(self, monkeypatch):
        inspector = self._inspector(monkeypatch)
        inspector.show("P1", 7, storage_timepoint=1, crop=True)
        result = inspector.show("P1", 7, storage_timepoint=1, crop=False)
        assert result["crop_layers"] == 0
        assert not [layer for layer in inspector._viewer.layers if layer.name.endswith(" crop")]


@pytest.mark.unit
class TestGoToObjectId:
    """Typing an object id, adapted from the track filter's typed box.

    Reported from real use: with "show selected" unchecked the object's mask is
    one of hundreds on screen and there is no way back to it.
    """

    def _inspector(self, monkeypatch):
        import sys
        import types

        from bfs2.visualization.inspection_viewer import InspectionViewer

        fake_napari = types.ModuleType("napari")
        fake_layers = types.ModuleType("napari.layers")
        fake_layers.Labels = TestCropLayers._Layer
        fake_napari.layers = fake_layers
        monkeypatch.setitem(sys.modules, "napari", fake_napari)
        monkeypatch.setitem(sys.modules, "napari.layers", fake_layers)

        stack = np.zeros((1, 6, 16, 16), dtype=np.int32)
        stack[0, 4, 5:8, 6:10] = 7  # object 7 lives on z=4
        stack[0, 1, 1:3, 1:3] = 9

        class Dims(FakeDims):
            current_step = (0, 0, 0, 0)

        class FakeViewer:
            window = object()

            def __init__(self):
                self.layers = _ClearableLayers()
                self.dims = Dims(3)

        inspector = InspectionViewer(raw_source=None, mask_source="/data")
        inspector._viewer = FakeViewer()
        layer = TestCropLayers._Layer("P1_C0 masks", stack)
        inspector._labels_layers = [layer]
        inspector._viewer.layers.append(layer)
        return inspector, layer

    def test_it_points_every_layer_at_the_typed_object(self, monkeypatch):
        inspector, layer = self._inspector(monkeypatch)
        inspector.go_to_object(7, isolate=True)
        assert layer.selected_label == 7

    def test_it_navigates_z_even_when_isolation_is_off(self, monkeypatch):
        """Without the Z hop, "selected" is invisible if the object is 40 slices away."""
        inspector, layer = self._inspector(monkeypatch)
        result = inspector.go_to_object(7, isolate=False)
        assert result["z_set"] == 4
        assert layer.show_selected_label is False

    def test_isolation_follows_the_checkbox_not_the_display_mode(self, monkeypatch):
        inspector, layer = self._inspector(monkeypatch)
        inspector.go_to_object(7, isolate=True)
        assert layer.show_selected_label is True

    def test_a_different_id_moves_to_a_different_z(self, monkeypatch):
        inspector, _layer = self._inspector(monkeypatch)
        assert inspector.go_to_object(9, isolate=True)["z_set"] == 1

    def test_the_timepoint_is_not_changed(self, monkeypatch):
        """Typing an id asks to find an object, not to move off the frame."""
        inspector, _layer = self._inspector(monkeypatch)
        inspector.go_to_object(7, isolate=True)
        assert not [c for c in inspector._viewer.dims.calls if c[0] == f"step{TIME_AXIS}"]

    def test_an_object_that_is_not_there_does_not_move_z(self, monkeypatch):
        inspector, _layer = self._inspector(monkeypatch)
        assert inspector.go_to_object(4242, isolate=True)["z_set"] is None


@pytest.mark.unit
class TestResegmentedCropLayer:
    """The corrected mask is the whole field again, so the split being judged
    is back behind every other nucleus -- the occlusion crops exist to remove."""

    class _Proposal:
        def __init__(self, original, corrected, new_ids, label_id=7):
            from types import SimpleNamespace

            self.original, self.corrected, self.new_ids = original, corrected, new_ids
            self.target = SimpleNamespace(label_id=label_id)

    def _inspector(self, monkeypatch):
        import sys
        import types

        from bfs2.visualization.inspection_viewer import InspectionViewer

        fake_napari = types.ModuleType("napari")
        fake_layers = types.ModuleType("napari.layers")
        fake_layers.Labels = TestCropLayers._Layer
        fake_napari.layers = fake_layers
        monkeypatch.setitem(sys.modules, "napari", fake_napari)
        monkeypatch.setitem(sys.modules, "napari.layers", fake_layers)

        class FakeViewer:
            window = object()

            def __init__(self):
                self.layers = _ClearableLayers()
                self.dims = FakeDims(3)

            def add_labels(self, data, name=None, **kwargs):
                layer = TestCropLayers._Layer(name, data, **kwargs)
                self.layers.append(layer)
                return layer

        inspector = InspectionViewer(raw_source=None, mask_source="/data")
        inspector._viewer = FakeViewer()
        inspector._layer_scale = (1, 0.5, 0.16, 0.16)
        return inspector

    def _masks(self):
        original = np.zeros((6, 16, 16), dtype=np.int32)
        original[2:4, 5:8, 6:10] = 7
        corrected = original.copy()
        corrected[2:4, 5:8, 8:10] = 12  # split into 7 and 12
        return original, corrected

    def test_it_adds_a_crop_not_the_whole_volume(self, monkeypatch):
        inspector = self._inspector(monkeypatch)
        original, corrected = self._masks()
        layer = inspector.show_resegmented_crop(self._Proposal(original, corrected, [12]), padding=(0, 0, 0))
        assert layer.data.shape == (2, 3, 4)

    def test_it_lands_where_the_original_was(self, monkeypatch):
        inspector = self._inspector(monkeypatch)
        original, corrected = self._masks()
        layer = inspector.show_resegmented_crop(self._Proposal(original, corrected, [12]), padding=(0, 0, 0))
        assert layer.kwargs["translate"] == pytest.approx((1.0, 0.8, 0.96))
        assert layer.kwargs["blending"] == "additive"

    def test_it_selects_the_first_new_fragment(self, monkeypatch):
        inspector = self._inspector(monkeypatch)
        original, corrected = self._masks()
        layer = inspector.show_resegmented_crop(self._Proposal(original, corrected, [12]))
        assert layer.selected_label == 12

    def test_it_carries_both_fragments(self, monkeypatch):
        """Cropping off one half would make a successful split look like a no-op."""
        inspector = self._inspector(monkeypatch)
        original, corrected = self._masks()
        layer = inspector.show_resegmented_crop(self._Proposal(original, corrected, [12]), padding=(0, 0, 0))
        assert set(np.unique(layer.data)) >= {7, 12}

    def test_rerunning_replaces_rather_than_stacks(self, monkeypatch):
        """Iterating settings on one object would otherwise pile up layers."""
        inspector = self._inspector(monkeypatch)
        original, corrected = self._masks()
        for _ in range(3):
            inspector.show_resegmented_crop(self._Proposal(original, corrected, [12]))
        assert len(inspector._viewer.layers) == 1

    def test_an_object_with_no_footprint_adds_nothing(self, monkeypatch):
        inspector = self._inspector(monkeypatch)
        original, corrected = self._masks()
        assert inspector.show_resegmented_crop(self._Proposal(original, corrected, [12], label_id=999)) is None

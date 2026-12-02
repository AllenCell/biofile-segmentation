"""Open one contact-sheet tile in napari, in 3D with just that mask visible.

Three orthogonal max-projections settle most calls, but not all of them: a
prophase nucleus that looks partially segmented from the side, or two nuclei the
projections stack on top of each other, need the volume. This opens exactly the
object under review — right scene, right timepoint, right Z, everything else
hidden — so the judgement takes a second rather than a hunt.

A *lightweight* viewer: the scene's image and label layers and nothing else. The
full annotator interface is not reused because its navigation lives in closures
inside ``create_full_annotation_interface`` and is only reachable on a live
annotator; and because this window is for looking, while the class is decided
back in the review window where the keyboard already is.

:func:`focus_object_in_3d` is separated from the viewer that owns the layers so
its ordering can be tested against a recording double, with no napari import.
That ordering is the part that breaks silently.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.segmentation.tracker_merge_correction import bbox_from_label
from bfs2.visualization.annotation_widget import (
    apply_selected_label,
    apply_show_selected,
    labels_z_axis,
    show_selected_only_in_3d,
    z_center_of_label,
)
from bfs2.visualization.napari_keys import single_shot

logger = logging.getLogger(__name__)

TIME_AXIS = 0

# Context kept around the object's bounding box, in voxels, as (z, y, x) -- the
# same per-axis `padding` shape the ROI and re-segmentation crops use. Z is the
# smallest of the three on purpose: the nuclei stacked above and below are what
# the crop exists to remove, so padding Z generously would put them straight
# back. The y/x pad matches roi_detection's default.
DEFAULT_CROP_PADDING = (2, 8, 8)


def padded_bbox(
    bbox: tuple[int, int, int, int, int, int],
    shape: tuple[int, ...],
    padding: tuple[int, int, int] = DEFAULT_CROP_PADDING,
) -> tuple[int, int, int, int, int, int]:
    """Grow a half-open ``(z0, y0, x0, z1, y1, x1)`` box, clipped to ``shape``.

    Cropping exactly on the mask's edge makes a mask that was genuinely
    truncated look identical to one that merely reaches the crop boundary --
    and telling those two apart is the call being made on a partial prophase
    nucleus. A little context is what makes the difference visible.
    """
    z0, y0, x0, z1, y1, x1 = (int(v) for v in bbox)
    pz, py, px = (int(v) for v in padding)
    depth, height, width = (int(v) for v in shape[-3:])
    return (
        max(0, z0 - pz),
        max(0, y0 - py),
        max(0, x0 - px),
        min(depth, z1 + pz),
        min(height, y1 + py),
        min(width, x1 + px),
    )


def crop_timepoint(data: Any, timepoint_index: int, bbox: tuple[int, int, int, int, int, int]) -> np.ndarray:
    """One timepoint's ``bbox`` sub-volume of a ``(T, Z, Y, X)`` array, as numpy.

    Sliced before it is computed, so a Dask-backed layer reads only the chunks
    the box touches instead of the whole stack -- the OOM this codebase keeps
    re-learning.
    """
    z0, y0, x0, z1, y1, x1 = bbox
    frame = data[int(timepoint_index)][z0:z1, y0:y1, x0:x1]
    return np.asarray(frame.compute() if hasattr(frame, "compute") else frame)


def crop_translate(bbox: tuple[int, int, int, int, int, int], scale: tuple[float, ...]) -> tuple[float, float, float]:
    """The world-space offset that puts a crop back where it was cut from.

    napari composes ``world = scale * data + translate``, so the offset is in
    world units -- microns here, not voxels. Handing it voxel indices lands the
    crop at a fraction of its true depth, floating inside the volume it was
    supposed to sit exactly on top of.
    """
    z, y, x = (float(origin) * float(step) for origin, step in zip(bbox[:3], scale[:3], strict=True))
    return (z, y, x)


def focus_object_in_3d(
    viewer: Any,
    labels_layers: list[Any],
    object_id: int,
    storage_timepoint: int,
    volume_for_z: np.ndarray | None = None,
    ndisplay: int = 3,
) -> dict[str, Any]:
    """Point a viewer at one object and isolate it. Returns what it did.

    Order matters and is the whole reason this is a named function:

    1. **Timepoint first.** Z is meaningless until the right volume is shown.
    2. **``ndisplay`` after any scene load, never during one.** The scene loader
       forces 2D while it rebuilds layers — it crashes otherwise, reading a
       cursor position against layers mid-swap — and restores the original
       afterwards. A 3D set during the load is silently reverted.
    3. **``selected_label`` on EVERY labels layer.** In 3D each layer draws only
       its own selection, so a nuclei layer left at its default of 1 renders
       cell 1's nucleus beside the selected cell — a nucleus apparently outside
       its cell.
    4. **Isolation only in 3D.** In 2D it hides every other mask and the next
       object cannot be found; in 3D the field occludes the object entirely.
    5. **Z last**, because the timepoint change resets it.

    The caller must already hold the layer-write guard: assigning
    ``selected_label`` re-emits ``events.selected_label``, which any attached
    canvas handler reads back as a click.
    """
    result: dict[str, Any] = {"timepoint_set": False, "z_set": None, "layers_selected": 0}

    try:
        viewer.dims.set_current_step(axis=TIME_AXIS, value=max(0, int(storage_timepoint) - 1))
        result["timepoint_set"] = True
    except Exception as exc:  # noqa: BLE001 - a viewer without dims is still worth showing
        logger.debug(f"Could not set the timepoint: {exc}")

    try:
        viewer.dims.ndisplay = int(ndisplay)
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"Could not set ndisplay: {exc}")

    isolate = show_selected_only_in_3d(getattr(viewer.dims, "ndisplay", ndisplay))
    result.update(select_object_in_layers(viewer, labels_layers, object_id, isolate, volume_for_z))
    return result


def select_object_in_layers(
    viewer: Any,
    labels_layers: list[Any],
    object_id: int,
    isolate: bool,
    volume_for_z: np.ndarray | None = None,
) -> dict[str, Any]:
    """Point every labels layer at ``object_id``, isolate or not, and go to its Z.

    Split out of :func:`focus_object_in_3d` so typing an id into the viewer's
    own box takes exactly the same path as clicking a tile does -- including
    the Z hop, which is what makes an object findable again when isolation is
    switched off and its mask is one of hundreds on screen.

    The timepoint and ``ndisplay`` are deliberately not touched here: this is
    used while the reviewer is already looking at a loaded scene, and moving
    either out from under them is not what typing an id asks for.

    The caller must already hold the layer-write guard: assigning
    ``selected_label`` re-emits ``events.selected_label``, which any attached
    canvas handler reads back as a click.
    """
    result: dict[str, Any] = {
        "layers_selected": apply_selected_label(labels_layers, object_id),
        "isolated": isolate,
        "z_set": None,
    }
    apply_show_selected(labels_layers, isolate)

    # Only a (Z, Y, X) volume has a Z to navigate. labels_z_axis returns None for
    # anything else on purpose: guessing an axis moved the canvas along Y to an
    # unrelated position while looking like it had worked.
    if volume_for_z is not None and getattr(volume_for_z, "ndim", 0) == 3:
        centre = z_center_of_label(volume_for_z, int(object_id))
        if centre is not None:
            axis = labels_z_axis(4)  # the layer is (T, Z, Y, X); this volume is its Z stack
            if axis is not None:
                try:
                    viewer.dims.set_current_step(axis=axis, value=int(round(centre)))
                    result["z_set"] = int(round(centre))
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"Could not navigate Z: {exc}")
    return result


def _configure_volume_rendering(layer: Any) -> None:
    """Make an image layer readable as a volume, matching the rest of BFS2.

    napari's default is plain ``mip``: the brightest voxel along each ray with no
    depth falloff, so a stack renders as a flat blob and near/far structure — the
    whole reason for opening 3D on a borderline nucleus — is lost.
    ``attenuated_mip`` is what napari_launch already uses for exactly this.

    Contrast is reset after the layer is added because napari infers it from
    whatever chunk it happened to touch, which on a lazily-loaded stack is often
    unrepresentative and leaves the volume looking empty.
    """
    try:
        layer.rendering = "attenuated_mip"
    except Exception as exc:  # noqa: BLE001 - a rendering mode is cosmetic, not fatal
        logger.debug(f"Could not set attenuated_mip on {getattr(layer, 'name', layer)!r}: {exc}")
    try:
        layer.reset_contrast_limits()
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"Could not reset contrast limits: {exc}")


class InspectionViewer:
    """Owns one napari viewer, reused across every "open in napari" click.

    Rebuilding a viewer per click is slow and loses the camera the reviewer just
    set; caching the loaded scene means clicking through several objects in one
    scene costs one load.
    """

    def __init__(
        self,
        raw_source: str | Path | None,
        mask_source: str | Path | None,
        source_type: str = "auto",
        voxel_size: tuple[float, float, float] = (0.5, 0.16, 0.16),
        image_channels: list[int] | None = None,
        mask_channels: list[int] | None = None,
    ) -> None:
        self.raw_source = str(raw_source) if raw_source else None
        self.mask_source = str(mask_source) if mask_source else None
        self.source_type = source_type
        self.voxel_size = voxel_size
        self.image_channels = image_channels
        self.mask_channels = mask_channels
        self._viewer: Any = None
        self._scene: str | None = None
        self._labels_layers: list[Any] = []
        # Image layers are tracked too, because a bounding-box crop is taken
        # from them as well as from the masks -- the intensity is what a
        # borderline call is actually made on.
        self._image_layers: list[Any] = []
        self._crop_layers: list[Any] = []
        self._label_volumes: dict[int, np.ndarray] = {}
        # The scale the scene's layers were added with, so a candidate added
        # later lines up with them instead of rendering at voxel scale.
        self._layer_scale: tuple[float, ...] | None = None
        # Class shortcuts are re-bound whenever the viewer is (re)built, so a
        # closed-and-reopened window does not silently lose them.
        self._class_shortcuts: dict[str, str] = {}
        self._on_class: Any = None
        self._object_id_widget: Any = None

    @property
    def available(self) -> bool:
        """Whether a scene can be loaded at all."""
        return bool(self.raw_source or self.mask_source)

    def unavailable_reason(self) -> str:
        """Why the button is disabled, naming the missing argument."""
        if not self.available:
            return "Pass --raw_dir / --mask_dir to enable opening a tile in napari"
        return ""

    def _ensure_viewer(self) -> Any:
        if self._viewer is not None:
            try:  # a closed viewer's window is gone; rebuild rather than raise
                _ = self._viewer.window
                return self._viewer
            except Exception:  # noqa: BLE001
                logger.debug("The inspection viewer was closed; rebuilding it")
                self._viewer = None
                self._scene = None
        import napari

        self._viewer = napari.Viewer(title="BFS inspection")
        self._bind_class_shortcuts()
        self._add_object_id_widget()
        return self._viewer

    def set_class_shortcuts(self, shortcuts: dict[str, str], on_class: Any) -> None:
        """Let the class be assigned from the napari window itself.

        Some objects can only be called in 3D — a prophase nucleus that looks
        partially segmented in projection, two nuclei the projections stack — and
        without this the reviewer has to click back to the other window before
        they can press the key, on every hard object. Which are precisely the
        objects 3D was opened for.

        The default template's keys (q w g h j k c n u) were chosen to avoid
        napari's own bindings, so they are safe to claim here.
        """
        self._class_shortcuts = dict(shortcuts or {})
        self._on_class = on_class
        if self._viewer is not None:
            self._bind_class_shortcuts()

    def _bind_class_shortcuts(self) -> None:
        if self._viewer is None or not self._class_shortcuts or self._on_class is None:
            return
        for key, class_name in self._class_shortcuts.items():
            try:
                self._viewer.bind_key(key, single_shot(self._make_class_handler(class_name)), overwrite=True)
            except Exception as exc:  # noqa: BLE001 - one refused key must not cost the rest
                logger.debug(f"Could not bind {key!r} in the inspection viewer: {exc}")
        logger.info(f"Class shortcuts available in the napari window: {sorted(self._class_shortcuts)}")

    def _make_class_handler(self, class_name: str) -> Any:
        def handler(_viewer: Any) -> None:
            if self._on_class is None:
                return
            try:
                self._on_class(class_name)
            except Exception as exc:  # noqa: BLE001 - a handler error must not wedge the viewer
                logger.exception(f"Assigning {class_name!r} from the napari window failed: {exc}")

        return handler

    def _load_scene(self, scene_id: str) -> list[Any]:
        """Add this scene's image and label layers. Cached per scene.

        The viewer is ensured *before* the cache is consulted: a closed viewer
        is rebuilt by _ensure_viewer, which clears _scene, and checking the
        cache first would hand back layers belonging to the window that was
        just closed.
        """
        from bfs2.visualization.napari_viewer import load_position_data_auto

        viewer = self._ensure_viewer()
        if self._scene == scene_id and self._labels_layers:
            return self._labels_layers
        viewer.layers.clear()
        self._labels_layers = []
        self._image_layers = []
        self._crop_layers = []
        self._label_volumes = {}

        result = load_position_data_auto(
            position=scene_id,
            raw_source=self.raw_source or self.mask_source,
            mask_source=self.mask_source or self.raw_source,
            source_type=self.source_type,
            voxel_size=self.voxel_size,
            image_channels=self.image_channels,
            mask_channels=self.mask_channels,
        )
        channel_data = result[0] if isinstance(result, tuple) else result
        scale = result[1] if isinstance(result, tuple) and len(result) > 1 else self.voxel_size

        # The same builders the Classify and Visualize windows use, rather than a
        # bare viewer.add_image. Three things come with them. The layer names
        # match those windows exactly -- they read `ch0` / `mask ch0` here and
        # `<scene>_C0 <folder>` / `<scene>_C0 masks` there, so nothing lined up
        # between the two windows a reviewer moves between. Blending is additive,
        # so layers stack instead of the top one hiding the rest. And both carry
        # the napari #7407 workarounds (get_value, thumbnails) that 4D Dask in 3D
        # needs, which this window was going without.
        from bfs2.visualization.napari_viewer import add_image_layer, add_labels_layer, source_folder_label

        raw_folder = Path(self.raw_source or self.mask_source or "raw").name
        mask_folder = source_folder_label(self.mask_source, scene_id) if self.mask_source else ""
        for channel in sorted(channel_data or {}):
            image, labels = channel_data[channel][0], channel_data[channel][1]
            if image is not None:
                layer = add_image_layer(
                    viewer,
                    image,
                    f"{scene_id}_C{channel}",
                    (float(scale[0]), float(scale[1]), float(scale[2])),
                    blending="additive",
                    channel=channel,
                    layer_suffix=raw_folder,
                )
                # add_image_layer leaves plain mip; depth falloff is the reason
                # this window is opened at all.
                _configure_volume_rendering(layer)
                self._image_layers.append(layer)
            if labels is not None:
                # is_tracked comes from the loader, exactly as it does in
                # widgets.py -- it decides the `masks` / `tracked` suffix, and
                # hardcoding it here would rename the same data differently in
                # the two windows, which is the mismatch being fixed.
                entry = channel_data[channel]
                is_tracked = bool(entry[3]) if len(entry) > 3 else False
                layer = add_labels_layer(
                    viewer,
                    labels,
                    f"{scene_id}_C{channel}",
                    (float(scale[0]), float(scale[1]), float(scale[2])),
                    blending="additive",
                    is_tracked=is_tracked,
                    layer_folder=mask_folder,
                )
                self._labels_layers.append(layer)

        self._scene = scene_id
        self._layer_scale = (1, *scale)
        return self._labels_layers

    def _all_labels_layers(self) -> list[Any]:
        """Every Labels layer currently in the viewer.

        Read off the viewer rather than from what _load_scene tracked, because a
        re-segmentation candidate is added later and would otherwise be missed.
        One un-isolated Labels layer is enough to ruin the view: its full field of
        masks renders in front of the object under review, which is the occlusion
        isolating exists to remove.
        """
        if self._viewer is None:
            return []
        try:
            import napari

            return [layer for layer in self._viewer.layers if isinstance(layer, napari.layers.Labels)]
        except Exception as exc:  # noqa: BLE001 - fall back to what we tracked
            logger.debug(f"Could not enumerate the viewer's Labels layers: {exc}")
            return list(self._labels_layers)

    def _z_volume(self, timepoint_index: int) -> np.ndarray | None:
        """One timepoint of the primary labels layer, materialised for the Z lookup.

        Cached per timepoint, and one timepoint only — never the whole stack.
        Materialising a lazy stack to find a centroid would load every timepoint
        into RAM, which is the OOM this codebase has hit repeatedly.
        """
        if not self._labels_layers:
            return None
        if timepoint_index in self._label_volumes:
            return self._label_volumes[timepoint_index]
        data = self._labels_layers[0].data
        try:
            frame = data[timepoint_index]
            volume = np.asarray(frame.compute() if hasattr(frame, "compute") else frame)
        except Exception as exc:  # noqa: BLE001 - Z navigation is a convenience
            logger.debug(f"Could not materialise the labels volume for Z navigation: {exc}")
            return None
        self._label_volumes = {timepoint_index: volume}  # single entry: one volume at a time
        return volume

    def _remove_crop_layers(self) -> None:
        """Drop the previous object's crops, so they do not accumulate."""
        if self._viewer is None:
            return
        for layer in self._crop_layers:
            try:
                self._viewer.layers.remove(layer)
            except Exception as exc:  # noqa: BLE001 - already gone is the same outcome
                logger.debug(f"Could not remove a crop layer: {exc}")
        self._crop_layers = []

    def _add_crop_layers(
        self,
        object_id: int,
        timepoint_index: int,
        labels_volume: np.ndarray,
        padding: tuple[int, int, int] = DEFAULT_CROP_PADDING,
    ) -> list[Any]:
        """Add the object's 3D bounding box as its own image and mask layers.

        In the whole volume the nuclei above and below the one under review sit
        in front of it along the viewing ray, and no amount of rotating gets
        them out of the way: the object is on screen but unreadable. A crop of
        just its bounding box, translated back to the world position it came
        from, sits exactly inside the full volume -- so the reviewer toggles
        between "this object alone" and "this object in context" without either
        one moving.

        Added as 3D ``(Z, Y, X)`` beside the scene's 4D layers, the way a
        re-segmentation candidate already is. napari right-aligns the axes, so
        a crop shows at every timepoint; it is replaced on the next inspection,
        which is the only navigation this window does.
        """
        self._remove_crop_layers()
        bbox = bbox_from_label(labels_volume, int(object_id))
        if bbox is None:
            logger.warning(
                f"Object {object_id} is not in the labels volume at timepoint index "
                f"{timepoint_index}; no bounding-box crop was added"
            )
            return []
        box = padded_bbox(bbox, labels_volume.shape, padding)
        viewer = self._ensure_viewer()
        # The scene's layers carry a leading time scale; a crop is one timepoint,
        # so it takes the spatial part. Without it the crop renders at voxel units
        # beside micron-scaled originals and lands nowhere near them.
        scale = tuple(self._layer_scale[1:]) if self._layer_scale else tuple(self.voxel_size)
        translate = crop_translate(box, scale)

        for source in self._image_layers:
            try:
                data = crop_timepoint(source.data, timepoint_index, box)
            except Exception as exc:  # noqa: BLE001 - one missing crop is not the end of the inspection
                logger.warning(f"Could not crop image layer {getattr(source, 'name', source)!r}: {exc}")
                continue
            layer = viewer.add_image(
                data,
                name=f"{source.name} crop",
                scale=scale,
                translate=translate,
                blending="additive",
            )
            _configure_volume_rendering(layer)
            self._crop_layers.append(layer)

        for source in self._labels_layers:
            try:
                data = crop_timepoint(source.data, timepoint_index, box)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"Could not crop labels layer {getattr(source, 'name', source)!r}: {exc}")
                continue
            layer = viewer.add_labels(
                data,
                name=f"{source.name} crop",
                scale=scale,
                translate=translate,
                blending="additive",
            )
            self._crop_layers.append(layer)

        logger.info(
            f"Cropped object {object_id} to z{box[0]}:{box[3]} y{box[1]}:{box[4]} x{box[2]}:{box[5]} "
            f"-> {len(self._crop_layers)} layer(s) at {translate}"
        )
        return self._crop_layers

    def show(
        self,
        scene_id: str,
        object_id: int,
        storage_timepoint: int,
        ndisplay: int = 3,
        crop: bool = False,
    ) -> dict[str, Any]:
        """Open (or reuse) the viewer on one object, isolated in 3D.

        ``crop`` additionally adds the object's bounding box as separate image
        and mask layers -- see :meth:`_add_crop_layers`.
        """
        if not self.available:
            raise RuntimeError(self.unavailable_reason())
        labels_layers = self._load_scene(scene_id)
        if not labels_layers:
            raise RuntimeError(f"Scene {scene_id!r} loaded no label layers; nothing to isolate")
        timepoint_index = max(0, int(storage_timepoint) - 1)
        volume = self._z_volume(timepoint_index)
        if crop:
            # Before focusing, not after: focus_object_in_3d points *every*
            # Labels layer at the object and isolates it, and the crop masks are
            # Labels layers. Added afterwards they would sit there showing their
            # whole field, which is the occlusion the crop was added to remove.
            if volume is None:
                logger.warning("No labels volume available for this timepoint; no bounding-box crop was added")
            else:
                self._add_crop_layers(object_id, timepoint_index, volume)
        else:
            self._remove_crop_layers()
        result = focus_object_in_3d(
            self._viewer,
            self._all_labels_layers() or labels_layers,
            object_id=object_id,
            storage_timepoint=storage_timepoint,
            volume_for_z=volume,
            ndisplay=ndisplay,
        )
        result["crop_layers"] = len(self._crop_layers)
        self.set_object_id_box(object_id)
        logger.info(
            f"Inspecting {scene_id} t{storage_timepoint} object {object_id}: "
            f"{result['layers_selected']} layer(s) selected, isolated={result.get('isolated')}, "
            f"z={result.get('z_set')}, crop layers={result['crop_layers']}"
        )
        return result

    def show_resegmented_crop(self, proposal: Any, padding: tuple[int, int, int] = DEFAULT_CROP_PADDING) -> Any:
        """Add the re-segmented result as its own bounding-box crop layer.

        The full corrected mask is the whole field again, so the split being
        judged is back behind every other nucleus -- the same occlusion the
        crop layers exist to remove. Cropped to the object's own box and
        translated back to it, the new fragments sit exactly where the original
        was, beside the original crop, and the two can be toggled against each
        other.

        The box comes from the ORIGINAL mask: the corrected one holds several
        fragments whose union is that same footprint, so either would do, but
        the original is what the reviewer is comparing against.
        """
        viewer = self._ensure_viewer()
        name = f"resegmented crop (obj {proposal.target.label_id})"
        for layer in list(viewer.layers):
            if getattr(layer, "name", "") == name:
                viewer.layers.remove(layer)

        original = np.asarray(proposal.original)
        corrected = np.asarray(proposal.corrected)
        box = bbox_from_label(original, int(proposal.target.label_id))
        if box is None:
            logger.warning(f"Object {proposal.target.label_id} has no footprint; no re-segmented crop added")
            return None
        z0, y0, x0, z1, y1, x1 = padded_bbox(box, original.shape, padding)
        scale = tuple(self._layer_scale[1:]) if self._layer_scale else tuple(self.voxel_size)
        layer = viewer.add_labels(
            corrected[z0:z1, y0:y1, x0:x1],
            name=name,
            scale=scale,
            translate=crop_translate((z0, y0, x0, z1, y1, x1), scale),
            blending="additive",
        )
        # Isolate every Labels layer, the new one included: one left showing its
        # whole field renders in front of the split being judged.
        apply_show_selected(self._all_labels_layers(), show_selected_only_in_3d(getattr(viewer.dims, "ndisplay", 3)))
        if proposal.new_ids:
            layer.selected_label = int(proposal.new_ids[0])
        logger.info(f"Showing {name}: new ids {proposal.new_ids}")
        return layer

    def show_candidate(self, proposal: Any) -> None:
        """Add a re-segmentation candidate beside the original, isolated in 3D.

        A separate layer rather than a replacement, so the reviewer sees what
        changed rather than a mask that simply looks different from memory. The
        single corrected timepoint is added as a plain numpy array — it is one
        volume already in hand, so there is nothing to stream.

        Replaced on every run: iterating settings on one object would otherwise
        stack a dozen near-identical layers.
        """
        viewer = self._ensure_viewer()
        name = f"reseg candidate (obj {proposal.target.label_id})"
        for layer in list(viewer.layers):
            if getattr(layer, "name", "") == name:
                viewer.layers.remove(layer)
        corrected = np.asarray(proposal.corrected)
        # A candidate is one timepoint (Z, Y, X); the scene's layers are 4D
        # (T, Z, Y, X) with a leading time scale, so drop it. Without a scale the
        # candidate renders at voxel units beside micron-scaled originals and the
        # comparison the reviewer opened it for is meaningless.
        scale = self._layer_scale[1:] if self._layer_scale and corrected.ndim == 3 else None
        layer = viewer.add_labels(corrected, name=name, blending="additive", **({"scale": scale} if scale else {}))

        # Isolate EVERY Labels layer, not just the new one. The candidate makes a
        # third labels layer beside the cell and nuclei masks, and any one of them
        # left showing its full field renders in front of the split being judged.
        isolate = show_selected_only_in_3d(getattr(viewer.dims, "ndisplay", 3))
        layers = self._all_labels_layers()
        apply_show_selected(layers, isolate)
        if proposal.new_ids:
            layer.selected_label = int(proposal.new_ids[0])
        logger.info(f"Showing {name}: new ids {proposal.new_ids}, {len(layers)} labels layer(s) isolated={isolate}")

    def go_to_object(self, object_id: int, isolate: bool) -> dict[str, Any]:
        """Select ``object_id`` in the loaded scene and navigate to it.

        What the viewer's object-id box calls. No scene load and no timepoint
        change: this is for finding an object in what is already on screen.
        """
        volume = self._z_volume(self._current_timepoint_index())
        return select_object_in_layers(
            self._ensure_viewer(),
            self._all_labels_layers() or self._labels_layers,
            int(object_id),
            bool(isolate),
            volume,
        )

    def _current_timepoint_index(self) -> int:
        """Whichever timepoint the viewer is showing, defaulting to the first."""
        try:
            return int(self._viewer.dims.current_step[TIME_AXIS])
        except Exception as exc:  # noqa: BLE001 - a viewer without dims still has a first frame
            logger.debug(f"Could not read the current timepoint: {exc}")
            return 0

    def _add_object_id_widget(self) -> Any:
        """Dock a "go to object id" box, adapted from the track filter widget.

        Reported from real use: with "show selected" off, an object's mask is one
        of hundreds on screen and there is no way back to it. The track filter
        solves the same problem for track ids with a typed box plus a
        show-selected checkbox, so this is that widget's shape pointed at object
        ids -- including the Z hop, without which "selected" is still invisible
        if the object is forty slices away.

        The checkbox drives *every* Labels layer, not napari's own per-layer one:
        with two masks loaded, isolating one and not the other leaves the other's
        full field occluding the object.
        """
        from magicgui import magicgui

        @magicgui(
            object_id={"widget_type": "LineEdit", "label": "Object ID"},
            show_selected={"widget_type": "CheckBox", "text": "Show selected only (all masks)"},
            auto_call=True,
            layout="vertical",
        )
        def object_id_widget(object_id: str = "", show_selected: bool = True) -> None:
            """Jump to an object id in the scene already loaded."""
            text = str(object_id).strip()
            if not text:
                # An empty box is not an instruction; honour the checkbox alone so
                # unticking it still un-hides the field.
                apply_show_selected(self._all_labels_layers(), bool(show_selected))
                return
            try:
                requested = int(text)
            except ValueError:
                logger.warning(f"Object ID {text!r} is not a whole number")
                return
            result = self.go_to_object(requested, bool(show_selected))
            logger.info(
                f"Went to object {requested}: {result['layers_selected']} layer(s), "
                f"isolated={result['isolated']}, z={result['z_set']}"
            )

        self._object_id_widget = object_id_widget
        try:
            self._viewer.window.add_dock_widget(object_id_widget, area="left", name="Find object")
        except Exception as exc:  # noqa: BLE001 - the viewer is still usable without the box
            logger.debug(f"Could not dock the object-id widget: {exc}")
        return object_id_widget

    def set_object_id_box(self, object_id: int) -> None:
        """Show the object under review in the box, so it reads as the current one."""
        widget = getattr(self, "_object_id_widget", None)
        if widget is None:
            return
        try:
            # Blocked: assigning the value fires auto_call, which would re-run the
            # selection that just ran and fight the caller's own navigation.
            widget.object_id.changed.block()
            widget.object_id.value = str(int(object_id))
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"Could not update the object-id box: {exc}")
        finally:
            try:
                widget.object_id.changed.unblock()
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"Could not close the inspection viewer: {exc}")
        self._viewer = None
        self._scene = None
        self._labels_layers = []
        self._image_layers = []
        self._crop_layers = []
        self._label_volumes = {}

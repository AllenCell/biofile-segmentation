"""Parameters BFS2 derives from other parameters or from the input's metadata.

The GUI fills these in as the user works: Load Data copies channel names, counts and
voxel sizes from the file and recomputes the anisotropy ratio; enabling label-free
prediction points ``lf_nuclei_channel_index`` / ``lf_cell_channel_index`` at the
virtual channels it will write. A direct write to the params CSV (the Claude assistant,
a hand-edited spreadsheet) bypasses those pages, so the rules live here, pure, and both
the pages and the assistant call them. A stage that then finds a value missing fails
the same way whichever path set the rest.

:func:`resolve_dependent_params` applies every rule and says why each value changed.
It writes only registered parameters (the GUI's Save drops anything else).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from bfs2.config.voxel_sampling import voxel_file_updates
from bfs2.utils.folder_naming import is_label_free_source

#: Channel name rows the registry carries (``ch0_name`` .. ``ch3_name``).
CHANNEL_NAME_SLOTS = 4


@dataclass(frozen=True)
class DerivedParam:
    """One parameter a rule changed: the new value and why, in words a user can read."""

    key: str
    value: str
    reason: str


def _text(params: dict[str, Any], key: str) -> str:
    value = params.get(key, "")
    return "" if value is None else str(value).strip()


def _flag(params: dict[str, Any], key: str) -> bool:
    return _text(params, key).lower() in ("true", "1", "yes")


def _positive_int(text: str) -> int | None:
    try:
        value = int(float(text))
    except ValueError:
        return None
    return value if value > 0 else None


# ---------------------------------------------------------------- label-free
def label_free_channel_indices(channel_count: int) -> tuple[int, int]:
    """Where label-free prediction writes its virtual channels: (nuclei, cell).

    Preprocessing writes the predicted nuclei as ``C<channel_count>`` and the predicted
    cell as ``C<channel_count + 1>``, the first slots above the acquired channels.
    """
    return channel_count, channel_count + 1


def label_free_in_use(params: dict[str, Any]) -> bool:
    """Whether any enabled step makes or reads label-free virtual channels."""
    if _flag(params, "label_free_enabled") or _flag(params, "crop_use_label_free"):
        return True
    if _text(params, "seg_run_nuclei").lower() != "false" and is_label_free_source(
        _text(params, "seg_nuclei_input_source")
    ):
        return True
    return _flag(params, "seg_run_cyto") and is_label_free_source(_text(params, "seg_cell_input_source"))


def label_free_channel_updates(params: dict[str, Any], *, only_blank: bool) -> dict[str, str]:
    """The label-free channel indices to save, from ``channel_count``; {} while the count is unknown.

    ``only_blank`` keeps a value already set (the Segment page's rule); otherwise both
    follow the count (enabling label-free on the Preprocess page). An unknown or zero
    count changes nothing: index 0 would name a real acquired channel.
    """
    count = _positive_int(_text(params, "channel_count"))
    if count is None:
        return {}
    nuclei, cell = label_free_channel_indices(count)
    updates: dict[str, str] = {}
    for key, value in (("lf_nuclei_channel_index", str(nuclei)), ("lf_cell_channel_index", str(cell))):
        current = _text(params, key)
        if current == value or (only_blank and current):
            continue
        updates[key] = value
    return updates


# ---------------------------------------------------------------- metadata
def resolved_voxel_sizes(meta: dict | None, params: dict) -> tuple[float | None, float | None]:
    """Return the (xy, z) voxel sizes in µm the run will actually use.

    A value saved in the params wins over the file's own metadata — that is what
    an override is for — and anything non-positive or unparseable is treated as
    absent rather than as a number.
    """

    def pick(param_key: str, meta_key: str) -> float | None:
        for source in (params.get(param_key, ""), (meta or {}).get(meta_key)):
            try:
                value = float(str(source).strip())
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value
        return None

    return pick("voxel_xy_um", "voxel_size_x_um"), pick("voxel_z_um", "voxel_size_z_um")


def voxel_param_updates(
    meta: dict | None,
    params: dict,
    *,
    include_voxels: bool = True,
    clear_unknown: bool = True,
    legacy_follows: bool = False,
) -> dict[str, str]:
    """Return the voxel / anisotropy params that should change for this file.

    ``voxel_xy_um`` and ``voxel_z_um`` follow the file's metadata unless they
    hold a user override, which always survives -- see
    :func:`bfs2.config.voxel_sampling.voxel_file_updates` for the rule,
    ``clear_unknown`` and ``legacy_follows``.

    ``anisotropy_ratio`` is different: it is *derived* (z / xy), never typed, and
    was previously written only when blank. That froze whatever a project first
    saw — a project seeded from the old 0.5 / 0.16 defaults kept ``3.077`` after
    its voxels were corrected to an isotropic 0.145, and Cellpose was handed a
    threefold anisotropy for a cubic voxel. It is recomputed from the resolved
    voxel sizes every time, and cleared when they are unknown so a stale ratio
    cannot outlive the numbers it came from. Deliberate overrides live in
    ``seg_anisotropy_override`` / ``seg_anisotropy_override_value``.
    """
    updates: dict[str, str] = {}
    if include_voxels:
        updates = voxel_file_updates(meta, params, clear_unknown=clear_unknown, legacy_follows=legacy_follows)

    # Resolve against the updates just staged, not only what is already saved:
    # on the first load both voxels arrive together and the ratio must follow.
    merged = {**params, **updates}
    voxel_xy, voxel_z = resolved_voxel_sizes(meta, merged)
    ratio = str(voxel_z / voxel_xy) if voxel_xy and voxel_z else ""
    if _text(params, "anisotropy_ratio") != ratio:
        updates["anisotropy_ratio"] = ratio
    return updates


def channel_metadata_updates(meta: dict | None) -> dict[str, str]:
    """Channel count, names and name map from a file's metadata (Load Data's rule).

    Names always follow the file, and name slots past its channel count are cleared,
    so a previous file's extra channel cannot linger. A file reporting no channels
    changes nothing.
    """
    if not meta:
        return {}
    channels = list(meta.get("channels") or [])
    count = int(meta.get("num_channels", len(channels)) or 0)
    if count <= 0:
        return {}
    updates = {"channel_count": str(count)}
    name_map: dict[str, str] = {}
    for index, name in enumerate(channels):
        updates[f"ch{index}_name"] = str(name)
        name_map[f"C{index}"] = str(name)
    updates["channel_name_map"] = json.dumps(name_map)
    for index in range(count, CHANNEL_NAME_SLOTS):
        updates[f"ch{index}_name"] = ""
    return updates


# ---------------------------------------------------------------- segmentation method
#: The method each compartment's key must hold for a single-plane input.
SINGLE_PLANE_SEG_METHODS: dict[str, str] = {"seg_nuclei_method": "2d_stitched", "seg_cell_method": "2d_stitched"}


def plane_count_method_updates(num_z: Any, params: dict[str, Any]) -> dict[str, str]:
    """The segmentation methods to switch for an input with ``num_z`` planes.

    A 2-D image is a z-stack with one plane, and only 2D+stitching segments it:
    Cellpose's 3-D flows on one plane return an empty mask without an error (cpsam
    on a Cell Painting site: 0 nuclei, against 163 with 2D+stitching). A
    single-plane input therefore switches both methods to ``2d_stitched``; a stack,
    or an unknown plane count, keeps what the project chose (``3d_flows`` by default).
    """
    try:
        planes = int(num_z)
    except (TypeError, ValueError):
        return {}
    if planes != 1:
        return {}
    return {key: value for key, value in SINGLE_PLANE_SEG_METHODS.items() if _text(params, key) != value}


def ui_metadata(image_metadata: Any) -> dict[str, Any]:
    """The Load Data page's metadata dict from :class:`bfs2.io.metadata_extractor.ImageMetadata`."""
    return {
        "channels": list(image_metadata.channel_names or []),
        "num_channels": image_metadata.n_channels,
        "num_timepoints": image_metadata.n_timepoints,
        "voxel_size_x_um": image_metadata.voxel_size_x_um,
        "voxel_size_y_um": image_metadata.voxel_size_y_um,
        "voxel_size_z_um": image_metadata.voxel_size_z_um,
        "time_interval_ms": image_metadata.time_interval_ms,
        "num_z": metadata_plane_count(image_metadata),
    }


def metadata_plane_count(image_metadata: Any) -> int | None:
    """Z planes per stack from :class:`bfs2.io.metadata_extractor.ImageMetadata`; None when it has no Z axis."""
    dims = str(getattr(image_metadata, "dims", "") or "")
    shape = tuple(getattr(image_metadata, "shape", ()) or ())
    if "Z" not in dims or len(dims) != len(shape):
        return None
    return int(shape[dims.index("Z")])


# ---------------------------------------------------------------- all rules
#: Each derived parameter: when BFS2 sets it, and what reads it. bfs_list_params shows these.
PARAM_DEPENDENCIES: dict[str, str] = {
    "channel_count": "Set automatically from the input's metadata (Load Data). Label-free channel indices follow it.",
    "ch0_name": "Set automatically from the input's metadata (Load Data).",
    "ch1_name": "Set automatically from the input's metadata (Load Data).",
    "ch2_name": "Set automatically from the input's metadata (Load Data).",
    "ch3_name": "Set automatically from the input's metadata (Load Data).",
    "channel_name_map": "Set automatically from the input's metadata (Load Data).",
    "voxel_xy_um": "Set automatically from the input's metadata unless overridden. Required by segmentation "
    "and tracking (with voxel_z_um) when anisotropy_ratio is blank.",
    "voxel_z_um": "Set automatically from the input's metadata unless overridden. Required by segmentation "
    "and tracking (with voxel_xy_um) when anisotropy_ratio is blank.",
    "anisotropy_ratio": "Set automatically: voxel_z_um / voxel_xy_um, recomputed whenever they change. "
    "Override with seg_anisotropy_override instead of typing it.",
    "lf_nuclei_channel_index": "Set automatically to channel_count when label-free is used (enabled, or a "
    "Label-Free input source). Required by segmentation when seg_nuclei_input_source is Label-Free.",
    "lf_cell_channel_index": "Set automatically to channel_count + 1 when label-free is used.",
    "nuclei_channel_index": "Required by segmentation and tracking unless the nuclei input is Label-Free: "
    "a choice of which acquired channel holds the nuclei (no automatic value).",
    "seg_nuclei_method": "Set automatically to 2d_stitched when the input has one Z plane (3-D flows on a "
    "single plane finds nothing); a stack keeps the chosen method, 3d_flows by default.",
    "seg_cell_method": "Set automatically to 2d_stitched when the input has one Z plane, as seg_nuclei_method.",
    "seg_nuclei_input_source": "auto (the default) reads the folder the enabled preprocessing writes; a named "
    "source must be one it will write (e.g. 'Raw Denoised' needs denoise_enabled); bfs_check_setup checks it.",
    "seg_cell_input_source": "auto (the default) reads the folder the enabled preprocessing writes, never the "
    "denoised one; a named source must be one it will write when seg_run_cyto is on.",
    "seg_structure_input_source": "Must name a folder the enabled preprocessing will write when "
    "seg_structure_enable is on.",
}


def resolve_dependent_params(params: dict[str, Any], metadata: dict[str, Any] | None = None) -> list[DerivedParam]:
    """Every parameter the GUI would derive for ``params`` (and the input's ``metadata``), with reasons.

    ``metadata`` is the Load Data page's dict (see :func:`ui_metadata`); None skips the
    rules that read the file. Rules run in dependency order against the values the
    earlier ones produced, and only changed values are returned.
    """
    merged = dict(params)
    derived: list[DerivedParam] = []

    def record(updates: dict[str, str], reason: str) -> None:
        for key, value in updates.items():
            if _text(merged, key) != value:
                derived.append(DerivedParam(key, value, reason))
            merged[key] = value

    if metadata:
        record(channel_metadata_updates(metadata), "Read from the input's metadata, as Load Data does.")
        record(
            voxel_file_updates(metadata, merged, clear_unknown=False),
            "Voxel size read from the input's metadata, as Load Data does.",
        )
        record(
            plane_count_method_updates(metadata.get("num_z"), merged),
            "The input has one Z plane, and only 2D+stitching segments a single plane.",
        )
    xy, z = resolved_voxel_sizes(metadata, merged)
    if xy and z:
        # Without both voxels a typed ratio is the only Z information; leave it alone.
        record(
            voxel_param_updates(metadata, merged, include_voxels=False),
            "voxel_z_um / voxel_xy_um, recomputed whenever the voxel sizes change.",
        )
    if label_free_in_use(merged):
        count = _text(merged, "channel_count")
        record(
            label_free_channel_updates(merged, only_blank=False),
            f"Label-free writes its predicted nuclei as C{count} and cells as the next channel "
            f"(channel_count={count}), so the stages after it read those channels.",
        )
    return derived


__all__ = [
    "CHANNEL_NAME_SLOTS",
    "PARAM_DEPENDENCIES",
    "SINGLE_PLANE_SEG_METHODS",
    "DerivedParam",
    "channel_metadata_updates",
    "label_free_channel_indices",
    "label_free_channel_updates",
    "label_free_in_use",
    "metadata_plane_count",
    "plane_count_method_updates",
    "resolve_dependent_params",
    "resolved_voxel_sizes",
    "ui_metadata",
    "voxel_param_updates",
]

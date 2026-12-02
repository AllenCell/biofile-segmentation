"""Track and object selection from clicks, lassos, zones and napari, and the napari bridge.

A box or lasso on the main chart, on an extra graph panel or on an embedding panel
writes the selected objects' ``(scene, timepoint, object_id)`` keys into the
``dv-object-keys`` store (P1-13). The figure builders carry each point's scene and
object id in its customdata (``track_plots.CUSTOMDATA_SCENE_SLOT`` /
``CUSTOMDATA_OBJECT_SLOT``; the composite ``<dataset_id>::<scene>`` in a comparison);
the embedding panel publishes its keys in ``dv-embed-selection``. A tracked selection
still sets ``dv-tracks`` as before.

napari shows one scene at a time, so a push needs one scene: the rail's, or under
"All scenes" the one the double-clicked point names (:func:`napari_push_scene`). The
rail button is disabled under All scenes. A single untracked object is focused by its
label (``object_id``) rather than by a track.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from typing import Any

from bfs2.analytics.multi_store import decode_scene, encode_scene
from bfs2.analytics.track_plots import CUSTOMDATA_OBJECT_SLOT, CUSTOMDATA_SCENE_SLOT, selection_to_track_ids
from bfs2.ui.dashboard.context import (
    PRIMARY_CHART_PANEL_ID,
    DashboardConfig,
    ViewerContext,
    _cb_log,
    _normalize_dropdown,
    dv_verbose,
)
from bfs2.ui.dashboard.filter_state import FILTER_STATE_ID, OBJECT_KEYS_ID
from bfs2.ui.dashboard.panels import panel_type_map

__all__ = [
    "EMBED_TRACKS_ID",
    "NOTICE_ID",
    "OBJECT_KEYS_MAX",
    "apply_incoming_selection",
    "assemble_zone_bounds",
    "build_dblclick_highlight",
    "capped_notice",
    "click_object_focus",
    "click_point_xy",
    "click_to_track_and_timepoint",
    "components",
    "embedding_object_keys",
    "embedding_selection_track_ids",
    "is_box_or_lasso",
    "merge_track_selection",
    "napari_button_props",
    "napari_push_scene",
    "napari_scene_refusal",
    "object_keys_payload",
    "panel_click_payload",
    "panel_click_to_track_ids",
    "point_object_key",
    "point_scene",
    "register",
    "releases_embedding_tracks",
    "scatter3d_click_to_track",
    "selection_in_scene",
    "selection_to_object_keys",
]

log = logging.getLogger(__name__)

#: The most object keys one selection writes into ``dv-object-keys``. A larger box or
#: lasso keeps the first ones and says so (in the payload's label and the notice).
OBJECT_KEYS_MAX = 10_000

#: The message shown for a selection or napari push that could not do what was asked.
NOTICE_ID = "dv-selection-notice"

#: The tracks the embedding selection last put in ``dv-tracks`` (``None`` for none), so
#: its Clear releases them and only them.
EMBED_TRACKS_ID = "dv-embed-tracks"

NAPARI_BUTTON_LABEL = "Visualize in napari"
NAPARI_BUTTON_ALL_SCENES_LABEL = "Pick a scene for napari"


# --------------------------------------------------------------------------- object keys


def _points(data: Mapping[str, Any] | None) -> list:
    """The ``points`` of a Plotly ``clickData`` / ``selectedData`` payload (``[]`` for none)."""
    return list(data.get("points") or []) if isinstance(data, Mapping) else []


def _as_int(value: Any) -> int | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number == number and number.is_integer() else None


def is_box_or_lasso(selected: Mapping[str, Any] | None) -> bool:
    """True for a box or lasso ``selectedData``, which carries the drawn ``range`` or ``lassoPoints``.

    A click on a chart in ``event+select`` click mode also reports ``selectedData``, with
    the one clicked point and neither key; it is a click, not an object selection.
    """
    return isinstance(selected, Mapping) and bool(selected.get("range") or selected.get("lassoPoints"))


def point_object_key(point: Mapping[str, Any] | None, default_scene: str | None = None) -> tuple[str, int, int] | None:
    """A plotted point's ``(scene, timepoint, object_id)`` key from its customdata, or ``None``.

    The 2-D builders put the timepoint at ``customdata[1]``, the scene at
    :data:`~bfs2.analytics.track_plots.CUSTOMDATA_SCENE_SLOT` and the object id at
    :data:`~bfs2.analytics.track_plots.CUSTOMDATA_OBJECT_SLOT`. A point without a scene
    takes ``default_scene`` (the one scene the view shows); a point without an object id,
    a timepoint or any scene has no key.
    """
    cd = point.get("customdata") if isinstance(point, Mapping) else None
    if not isinstance(cd, (list, tuple)) or len(cd) <= CUSTOMDATA_OBJECT_SLOT:
        return None
    object_id = _as_int(cd[CUSTOMDATA_OBJECT_SLOT])
    timepoint = _as_int(cd[1])
    scene = cd[CUSTOMDATA_SCENE_SLOT] or default_scene
    if object_id is None or timepoint is None or not scene:
        return None
    return str(scene), timepoint, object_id


def selection_to_object_keys(selected: Mapping[str, Any] | None, default_scene: str | None = None) -> list[list]:
    """Every selected point's ``[scene, timepoint, object_id]`` key, de-duplicated in selection order.

    A multi-Y chart draws each object once per feature, so the same key comes back
    from several traces; it is kept once.
    """
    points = _points(selected)
    keys: dict[tuple[str, int, int], None] = {}
    for point in points:
        key = point_object_key(point, default_scene)
        if key is not None:
            keys.setdefault(key, None)
    return [list(key) for key in keys]


def _objects(n: int) -> str:
    return f"{n:,} object{'' if n == 1 else 's'}"


def object_keys_payload(
    keys: Sequence[Sequence[Any]], source: str, limit: int = OBJECT_KEYS_MAX, total: int | None = None
) -> dict | None:
    """The ``dv-object-keys`` payload for ``keys`` (contract C1), capped at ``limit`` keys; ``None`` for none.

    ``{"keys": [[scene, timepoint, object_id], ...], "source": source, "label": text}``.
    A capped selection keeps its first ``limit`` keys and its label says so. ``total`` is
    the size of the selection ``keys`` was taken from when its sender already capped it
    (an embedding selection), so the label still counts every selected object.
    """
    if not keys:
        return None
    total = max(len(keys), int(total or 0))
    kept = min(len(keys), limit)
    label = _objects(total) if total <= kept else f"{kept:,} of {_objects(total)} (capped)"
    return {"keys": [list(k) for k in keys[:limit]], "source": str(source), "label": label}


def capped_notice(n_keys: int, limit: int = OBJECT_KEYS_MAX) -> str | None:
    """The notice for a selection larger than the cap, or ``None`` when it fits."""
    if n_keys <= limit:
        return None
    return (
        f"Selected {n_keys:,} objects; the object selection keeps the first {limit:,}. "
        "Draw a smaller box or lasso to select them all."
    )


def embedding_object_keys(payload: Mapping[str, Any] | None) -> list[list]:
    """The ``[scene, timepoint, object_id]`` keys of a ``dv-embed-selection`` payload.

    Its ``object_keys`` rows follow its ``key_columns`` (``dataset_id`` first when the
    store has one, which makes the scene the composite ``<dataset_id>::<scene_key>``, as a
    scene key is only unique within its project); a track or site selection has no object
    keys.
    """
    if not isinstance(payload, Mapping):
        return []
    columns = list(payload.get("key_columns") or [])
    if not {"scene_key", "timepoint", "object_id"} <= set(columns):
        return []
    i_scene, i_time, i_object = (columns.index(c) for c in ("scene_key", "timepoint", "object_id"))
    i_dataset = columns.index("dataset_id") if "dataset_id" in columns else None
    keys: dict[tuple[str, int, int], None] = {}
    for row in payload.get("object_keys") or []:
        if not isinstance(row, (list, tuple)) or len(row) < len(columns):
            continue
        timepoint, object_id = _as_int(row[i_time]), _as_int(row[i_object])
        if row[i_scene] is None or timepoint is None or object_id is None:
            continue
        scene = str(row[i_scene])
        if i_dataset is not None and row[i_dataset] is not None:
            scene = encode_scene(str(row[i_dataset]), scene)
        keys.setdefault((scene, timepoint, object_id), None)
    return [list(key) for key in keys]


def embedding_selection_track_ids(
    payload: Mapping[str, Any] | None, scene: str | None, scenes: Sequence[str]
) -> list[str]:
    """The track ids an embedding selection may set in ``dv-tracks`` (as strings), or ``[]``.

    Track ids are numbered per scene and ``dv-tracks`` applies to the scene the rail
    shows, so they are set only when every selected object is in that scene (or the
    project has a single scene).
    """
    if not isinstance(payload, Mapping):
        return []
    tracks = [t for t in (_as_int(v) for v in payload.get("track_ids") or []) if t is not None]
    picked = {str(s) for s in payload.get("scenes") or []}
    current = scene if scene is not None else (scenes[0] if len(scenes) == 1 else None)
    if not tracks or current is None or not picked or picked != {str(current)}:
        return []
    return [str(t) for t in sorted(set(tracks))]


def releases_embedding_tracks(current_tracks: Any, owned: Any) -> bool:
    """True when ``dv-tracks`` still holds exactly the tracks an embedding selection set (``owned``).

    The embedding panel's Clear then releases them; tracks another control has picked
    since are left alone.
    """
    if not isinstance(owned, list) or not owned or not isinstance(current_tracks, list):
        return False
    return sorted(str(t) for t in current_tracks) == sorted(str(t) for t in owned)


def selection_in_scene(payload: Mapping[str, Any] | None, scene: str | None) -> bool:
    """True when the ``dv-object-keys`` selection keeps an object once ``scene`` is picked (``None`` = All scenes).

    The store ANDs the scene with the object keys, so a selection with no key in the
    picked scene shows nothing at all. Scenes compare as the store's SQL does: by
    normalized scene key, and by project only when both values carry one.
    """
    from bfs2.analytics.track_data import norm_scene_value

    if scene is None or not isinstance(payload, Mapping):
        return True
    want_dataset, want = decode_scene(str(scene))
    for key in payload.get("keys") or []:
        if not isinstance(key, (list, tuple)) or not key:
            continue
        dataset, value = decode_scene(str(key[0]))
        same_project = dataset == want_dataset or None in (dataset, want_dataset)
        if same_project and norm_scene_value(value) == norm_scene_value(want):
            return True
    return False


# --------------------------------------------------------------------------- napari scene


def napari_push_scene(
    filter_scene: str | None, scenes: Sequence[str], point_scenes: Sequence[str | None] = ()
) -> str | None:
    """The one scene a napari push opens, or ``None`` when there is none.

    The rail's scene (the filter state's; ``None`` is All scenes), else the one scene
    the clicked or selected points name in their customdata (composite
    ``<dataset_id>::<scene>`` in a comparison, which the napari router opens the
    project of), else a single-scene project's only scene. "All scenes" and blank
    values are never a scene, so the picker's ``__all__`` value is never pushed.
    """
    scene = _normalize_dropdown(filter_scene)
    if scene is not None:
        return scene
    named = {s for s in (_normalize_dropdown(p) for p in point_scenes) if s is not None}
    if len(named) == 1:
        return named.pop()
    return scenes[0] if len(scenes) == 1 else None


def napari_scene_refusal(
    filter_scene: str | None, scenes: Sequence[str], point_scenes: Sequence[str | None] = ()
) -> str | None:
    """Why napari cannot be pushed now, or ``None`` when it can (:func:`napari_push_scene` finds one scene).

    napari shows one scene at a time: under "All scenes" a push needs points that name
    one scene, and a point without a scene, or a selection over several, has none.
    """
    if napari_push_scene(filter_scene, scenes, point_scenes) is not None:
        return None
    return "napari shows one scene at a time: pick a scene in the rail (All scenes is active)."


def napari_button_props(filter_scene: str | None, scenes: Sequence[str], state_ready: bool = True) -> tuple[bool, str]:
    """``(disabled, label)`` of the rail's "Visualize in napari" button."""
    if state_ready and napari_push_scene(filter_scene, scenes) is None:
        return True, NAPARI_BUTTON_ALL_SCENES_LABEL
    return False, NAPARI_BUTTON_LABEL


def click_object_focus(click_data: Mapping[str, Any] | None, default_scene: str | None = None) -> dict | None:
    """The clicked point as ``{"scene", "timepoint", "object_id"}`` when it carries an object key."""
    points = _points(click_data)
    key = point_object_key(points[0], default_scene) if points else None
    if key is None:
        return None
    scene, timepoint, object_id = key
    return {"scene": scene, "timepoint": timepoint, "object_id": object_id}


def point_scene(point: Mapping[str, Any] | None) -> str | None:
    """The scene a plotted point's customdata names (:data:`CUSTOMDATA_SCENE_SLOT`), or ``None``."""
    cd = point.get("customdata") if isinstance(point, Mapping) else None
    if isinstance(cd, (list, tuple)) and len(cd) > CUSTOMDATA_SCENE_SLOT and cd[CUSTOMDATA_SCENE_SLOT]:
        return str(cd[CUSTOMDATA_SCENE_SLOT])
    return None


def click_to_track_and_timepoint(click_data: dict | None, x_field: str | None) -> tuple[int | None, int | None]:
    """Extract the clicked track id and timepoint from a Plotly ``clickData`` payload.

    The track id comes from the clicked point's ``customdata`` (via
    :func:`selection_to_track_ids`). The timepoint is read from ``customdata[1]``
    (every builder stamps ``[track_id, timepoint, ...]`` — see CUSTOMDATA_LABELS),
    so it works for EVERY chart including scatter3d (whose X is a spatial axis,
    not the frame). Only when ``customdata[1]`` is absent do we fall back to the
    clicked ``x`` value, and then only when the X axis IS ``"timepoint"``.

    Returns ``(track_id | None, timepoint | None)``. Robust to ``None``/empty
    payloads, points without ``customdata``, and non-integer values.
    """
    track_ids = selection_to_track_ids(click_data)
    track_id = track_ids[0] if track_ids else None
    timepoint: int | None = None
    points = (click_data or {}).get("points") or []
    pt = points[0] if points and isinstance(points[0], dict) else None
    if track_id is not None and pt is not None:
        # Primary: customdata[1] carries the point's timepoint for every chart type.
        cd = pt.get("customdata")
        if isinstance(cd, (list, tuple)) and len(cd) > 1 and cd[1] is not None:
            try:
                timepoint = int(round(float(cd[1])))
            except (TypeError, ValueError):
                timepoint = None
        # Fallback: the X value, but only when the X axis is the timepoint.
        if timepoint is None and x_field == "timepoint":
            try:
                timepoint = int(round(float(pt.get("x"))))
            except (TypeError, ValueError):
                timepoint = None
    return track_id, timepoint


def merge_track_selection(current: list | None, additional: list | None) -> list[str]:
    """Union two track-id selections into a sorted, de-duplicated string list (pure, F6).

    Dash ``MultiSelect`` values are strings, so both inputs are coerced to ``int``
    (ignoring blanks / non-numeric tokens), unioned, sorted numerically, and
    returned as the string ids the ``dv-tracks`` control expects. Used to expand a
    click-selected track with its spatial nearest neighbours, and to fold an
    incoming napari selection into the current one.
    """

    def _ints(seq):
        out: set[int] = set()
        for v in seq or []:
            try:
                out.add(int(v))
            except (TypeError, ValueError):
                continue
        return out

    merged = _ints(current) | _ints(additional)
    return [str(t) for t in sorted(merged)]


def apply_incoming_selection(command: dict | None, last_seq: int) -> tuple[list[str] | None, int]:
    """Resolve a napari->dashboard ``selection.json`` command into track ids (pure, F6).

    ``command`` is the parsed payload from :func:`bfs2.visualization.ipc.read_selection`
    (``{"seq", "action": "select_tracks", "track_ids": [...]}``). When its ``seq``
    is newer than ``last_seq`` (a NEW selection napari just made), returns
    ``(track_ids_as_strings, new_seq)`` so the dashboard applies those ids to
    ``dv-tracks`` and cross-filters every plot. When the command is missing, stale
    (already applied), or not a ``select_tracks`` action, returns
    ``(None, last_seq)`` so the caller leaves ``dv-tracks`` untouched.
    """
    if not command:
        return None, last_seq
    seq = int(command.get("seq", 0))
    if seq <= int(last_seq):
        return None, last_seq
    if command.get("action") != "select_tracks":
        # Advance past a non-selection command so it isn't re-evaluated forever.
        return None, seq
    ids: list[str] = []
    for v in command.get("track_ids") or []:
        try:
            ids.append(str(int(v)))
        except (TypeError, ValueError):
            continue
    return ids, seq


def scatter3d_click_to_track(click_data: dict | None) -> int | None:
    """Extract the clicked track id from a scatter3d ``clickData`` payload (pure, F28).

    The 3D scatter places ``customdata[0] = track_id`` on every marker (the same
    selection contract as the 2D charts), so the clicked track id is just the
    first id :func:`selection_to_track_ids` recovers from the payload. Returns the
    clicked track id, or ``None`` for a missing/empty payload or a point without a
    recoverable track id. The app stores this in ``dv-lineage-focus`` and threads
    it into :func:`bfs2.analytics.lineage.build_lineage_tree_figure` as
    ``focus_track`` so the lineage view zooms to that track's subtree.
    """
    track_ids = selection_to_track_ids(click_data)
    return track_ids[0] if track_ids else None


def panel_click_payload(
    triggered_panel: str | None,
    graph_ids: list[dict] | None,
    click_values: list | None,
) -> dict | None:
    """Find the clickData payload of the EXTRA panel that fired (pure, F57).

    The ``{"type": "dv-panel-graph", "panel": ALL}`` clickData callback receives a
    parallel ``graph_ids`` list (each ``{"type", "panel"}``) and ``click_values``
    list (each panel's ``clickData``). Given the ``triggered_panel`` id (from
    ``ctx.triggered_id["panel"]``), this returns the matching panel's clickData
    payload — the one the user actually clicked — or ``None`` when the panel can't
    be matched (mismatched lengths, missing id, no trigger). Pure (no Dash) so the
    click→isolate mapping is unit-testable across chart types.
    """
    if not triggered_panel:
        return None
    target = str(triggered_panel)
    for gid, value in zip(graph_ids or [], click_values or [], strict=False):
        if isinstance(gid, dict) and str(gid.get("panel")) == target:
            return value
    return None


def panel_click_to_track_ids(
    triggered_panel: str | None,
    graph_ids: list[dict] | None,
    click_values: list | None,
) -> list[int]:
    """Map an EXTRA panel's click to its clicked track id(s) (pure, F57).

    Resolves the triggered panel's clickData via :func:`panel_click_payload`, then
    reads ``customdata[0] = track_id`` via :func:`selection_to_track_ids`. A single
    point click yields a one-element list; an empty/unmatched click yields ``[]``.
    Used so clicking a point in ANY extra panel (line/scatter/line+markers/trellis/
    scatter3d) isolates that track (sets ``dv-tracks``), not just box/lasso
    selections.
    """
    payload = panel_click_payload(triggered_panel, graph_ids, click_values)
    return selection_to_track_ids(payload)


def assemble_zone_bounds(
    x_range: list | tuple | None,
    y_range: list | tuple | None,
    z_range: list | tuple | None,
) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None]:
    """Assemble per-axis ``[lo, hi]`` slider values into a zone-bounds tuple (pure, F17).

    Returns ``(xmin, xmax, ymin, ymax, zmin, zmax)`` for
    :meth:`TrackDataStore.tracks_in_zone`. A missing / malformed axis range
    contributes ``(None, None)`` (unbounded on that axis), so a partially-set zone
    (e.g. only X/Y sliders moved) still selects sensibly. Each present
    ``[lo, hi]`` is coerced to floats and ordered so ``lo <= hi`` regardless of
    how the RangeSlider handed back its two thumbs.
    """

    def _axis(rng) -> tuple[float | None, float | None]:
        if not rng or len(rng) != 2 or rng[0] is None or rng[1] is None:
            return None, None
        lo, hi = float(rng[0]), float(rng[1])
        return (lo, hi) if lo <= hi else (hi, lo)

    xmin, xmax = _axis(x_range)
    ymin, ymax = _axis(y_range)
    zmin, zmax = _axis(z_range)
    return xmin, xmax, ymin, ymax, zmin, zmax


def click_point_xy(click_data: dict | None) -> tuple[float | None, float | None, float | None]:
    """Plotted ``(x, y, z)`` of the clicked point from a ``clickData`` payload (pure).

    Reads the clicked point's plotted coordinates (what the user sees) so a
    highlight marker/annotation can be pinned exactly on it. ``z`` is only present
    for a 3D (``Scatter3d``) point and is ``None`` otherwise. Each coordinate is
    independently ``None`` when missing or non-numeric, so a 2D point yields
    ``(x, y, None)`` and a bad payload yields ``(None, None, None)``.
    """
    points = (click_data or {}).get("points") or []
    pt = points[0] if points and isinstance(points[0], dict) else None
    if pt is None:
        return None, None, None

    def _num(value) -> float | None:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    return _num(pt.get("x")), _num(pt.get("y")), _num(pt.get("z"))


def build_dblclick_highlight(click_data: dict | None, x_field: str | None) -> dict | None:
    """Assemble the persisted double-click highlight payload (pure).

    Combines :func:`click_to_track_and_timepoint` (track id + timepoint) with the
    point's plotted coordinates (:func:`click_point_xy`) into the dict the
    ``dv-dblclick-highlight`` store carries: ``{track_id, timepoint, x, y, z}``.
    Returns ``None`` when the click resolves to no track (nothing to highlight), so
    a stray click never clobbers an existing highlight with an empty marker.
    """
    track_id, timepoint = click_to_track_and_timepoint(click_data, x_field)
    if track_id is None:
        return None
    x, y, z = click_point_xy(click_data)
    return {"track_id": int(track_id), "timepoint": timepoint, "x": x, "y": y, "z": z}


# Seconds after a napari launch during which a fresh launch is suppressed (the
# window is still cold-starting; clicks update it via IPC instead of relaunching).
NAPARI_STARTUP_GRACE_S = 20.0


def _resolve_scene_folder(mask_dir: str, scene: str | None, source_type: str) -> str | None:
    """Map a normalized scene key (e.g. ``S0``) to the real on-disk scene FOLDER.

    The store's ``scene_key`` is normalized (``S0``), but the volume loaders index
    scenes by the real folder name (e.g. ``..._S0``). Match the requested scene to
    a discovered position by normalized token, mirroring the napari script. Falls
    back to the original value when nothing matches (or discovery is unavailable),
    which is still correct for the store query (it re-normalizes).
    """
    if not scene or not mask_dir:
        return scene
    from bfs2.analytics.track_data import norm_scene_value

    try:
        if source_type == "zarr":
            from bfs2.visualization.zarr_loaders import discover_positions_zarr

            positions = discover_positions_zarr(str(mask_dir))
        else:
            from bfs2.visualization.napari_viewer import discover_positions

            positions = discover_positions(str(mask_dir))
    except Exception:  # noqa: BLE001 - discovery is best-effort; fall back to the given scene
        return scene
    token = norm_scene_value(scene)
    return next((p for p in positions if norm_scene_value(p) == token), scene)


def _dblclick_diag(cfg: DashboardConfig, msg: str) -> None:
    """Double-click->napari (and general) diagnostic, gated by ``dv_verbose()``.

    Emits via the module logger at DEBUG so — once the subprocess configures
    logging (launch.main) and verbose mode is on — these lines flow into the
    JSONL/console handlers like every other record. A no-op unless verbose,
    so the many call sites cost nothing in normal (non-debug) operation.
    ``cfg`` is retained in the signature so the call sites are unchanged.
    """
    if not dv_verbose():
        return
    log.debug("[DV-DBLCLICK] %s", msg)


def _push_to_napari(
    cfg: DashboardConfig,
    scene: str | None,
    track_ids: list[int],
    timepoint: int | None = None,
    zoom: bool = False,
    select_cell: bool = False,
    object_id: int | None = None,
) -> None:
    """Launch or update the napari window for the selected tracks (side effect).

    When ``timepoint`` is given and/or ``zoom`` is True (single-track focus), they
    are forwarded to napari so it jumps the time slider to ``timepoint``, zooms the
    camera onto the focused track, and (re)highlights it. ``select_cell`` (a
    single-track click) also drives the annotation widget to that cell.
    ``object_id`` with no ``track_ids`` focuses one untracked object instead: napari
    centres on that label at ``timepoint`` and selects it in the segmentation layer.

    A single window is reused per session: if napari is alive the selection is
    pushed over IPC; otherwise it is launched ONCE. A lock + cold-start grace
    window prevent a click landing mid-startup from spawning a SECOND window.
    """
    if not cfg.project_root or not cfg.session_id:
        _dblclick_diag(
            cfg,
            f"_push_to_napari SKIPPED (no project/session): project_root={bool(cfg.project_root)} session_id={bool(cfg.session_id)}",
        )
        return
    from bfs2.visualization import ipc, napari_launch

    mask_dir = cfg.mask_dirs[0] if cfg.mask_dirs else ""
    position = _resolve_scene_folder(mask_dir, scene, cfg.source_type) if scene else None
    _dblclick_diag(
        cfg,
        f"_push_to_napari called: tracks={track_ids} object={object_id} tp={timepoint} zoom={zoom} "
        f"select_cell={select_cell} position={position} "
        f"alive={ipc.is_alive(cfg.project_root, cfg.session_id, 'napari')}",
    )

    def _update() -> None:
        ipc.write_napari_command(
            cfg.project_root,
            cfg.session_id,
            track_ids=track_ids,
            position=position,
            mode="overlay",
            timepoint=timepoint,
            zoom=zoom,
            object_id=object_id,
            select_cell=select_cell,
        )

    # Fast path: window already alive -> just push the selection/focus.
    if ipc.is_alive(cfg.project_root, cfg.session_id, "napari"):
        _update()
        return

    # Launch path: serialize so concurrent Dash callback threads (and clicks
    # during the multi-second cold start) don't each spawn a window.
    with cfg._launch_lock:
        if ipc.is_alive(cfg.project_root, cfg.session_id, "napari"):
            _update()
            return
        if time.time() - cfg._last_launch_ts[0] <= NAPARI_STARTUP_GRACE_S:
            _dblclick_diag(cfg, "_push_to_napari grace-window active: updating via IPC instead of launching")
            # A launch is still cold-starting; update via IPC so the launching
            # napari applies the newest selection once its poll loop starts.
            _update()
            return
        _dblclick_diag(cfg, f"_push_to_napari LAUNCHING napari (cold start): tracks={track_ids} position={position}")
        napari_launch.launch_napari(
            cfg.project_root,
            cfg.image_dirs,
            cfg.mask_dirs,
            cfg.source_type,
            session_id=cfg.session_id,
            scene=position,
            initial_track_filter=track_ids,
            annotation_mode=cfg.annotation_mode,
            annotation_classes=cfg.annotation_classes,
            annotation_save_name=cfg.annotation_save_name,
            annotation_add_timestamp=cfg.annotation_add_timestamp,
            annotation_file=cfg.annotation_file,
        )
        cfg._last_launch_ts[0] = time.time()
        # launch_napari's seed carries only the track filter, so a follow-up
        # command (higher seq) applies the focus/cell-select on startup too.
        if timepoint is not None or zoom or select_cell or object_id is not None:
            _update()


def _emit_heartbeat(cfg: DashboardConfig) -> None:
    if not cfg.project_root or not cfg.session_id:
        return
    from bfs2.visualization import ipc

    # F77: a missed heartbeat is harmless (liveness is freshness-based, the next
    # tick recovers), so a transient write failure (PermissionError [WinError 32]
    # on a briefly-locked file) must NEVER propagate out of the heartbeat callback
    # as an HTTP 500. write_heartbeat already swallows OSError; guard the rest.
    try:
        ipc.write_heartbeat(cfg.project_root, cfg.session_id, "dashboard")
    except Exception:  # noqa: BLE001 - heartbeat is best-effort; never crash the callback
        pass


def components(vctx: ViewerContext) -> list:
    """The selection notice: a dismissible message pinned to the bottom right, hidden until needed;
    and the record of the tracks the embedding selection set (:data:`EMBED_TRACKS_ID`)."""
    import dash_mantine_components as dmc
    from dash import dcc

    notice = dmc.Alert(
        "",
        id=NOTICE_ID,
        title="Selection",
        color="yellow",
        variant="light",
        withCloseButton=True,
        hide=True,
        duration=10_000,
        w=420,
    )
    return [dmc.Affix(notice, position={"bottom": 16, "right": 16}), dcc.Store(id=EMBED_TRACKS_ID)]


def register(app, vctx: ViewerContext) -> None:
    """Register the selection callbacks (click, lasso, zone, neighbours, napari both ways) and the heartbeat."""
    from dash import ALL, Input, Output, State, callback, clientside_callback, ctx, no_update

    store = vctx.store
    cfg = vctx.cfg
    scenes = list(vctx.scenes)

    def rail_scene(filter_data) -> str | None:
        """The scene the rail shows, from the filter state (``None`` = All scenes, C5)."""
        state = vctx.filter_state(filter_data)
        return _normalize_dropdown(state.scene) if state is not None else napari_push_scene(None, scenes)

    def notice(message: str | None):
        """The notice outputs (children, hide) for ``message``; no_update for none."""
        return (message, False) if message else (no_update, no_update)

    # REVIEW-MED2: switching scene must clear the PREVIOUS scene's selected track
    # ids from dv-tracks — they don't exist in the new scene, so leaving them would
    # gate every plot to "No data" (an empty intersection). Clearing to [] shows ALL
    # tracks in the new scene. Runs on a genuine scene change only. An object selection
    # with no object in the new scene is cleared for the same reason; one that still
    # has objects there (an undo back to its scene, an All-scenes lasso) is kept.
    # The embedding's claim on the cleared tracks (EMBED_TRACKS_ID) goes too: track ids
    # are numbered per scene, so its Clear would otherwise release the same ids picked
    # in the new scene.
    @callback(
        Output("dv-tracks", "value", allow_duplicate=True),
        Output(OBJECT_KEYS_ID, "data", allow_duplicate=True),
        Output(EMBED_TRACKS_ID, "data", allow_duplicate=True),
        Input("dv-scene", "value"),
        State(OBJECT_KEYS_ID, "data"),
        prevent_initial_call=True,
    )
    def _clear_tracks_on_scene_change(scene, object_keys):
        keys = no_update if selection_in_scene(object_keys, _normalize_dropdown(scene)) else None
        return [], keys, None

    # F17: "Select zone" reads the x/y/z RangeSliders into a 3D bounding box and sets
    # dv-tracks to the tracks whose centroid falls inside it (store.tracks_in_zone),
    # cross-filtering every plot; the selection is also pushed to napari.
    @callback(
        Output("dv-tracks", "value", allow_duplicate=True),
        Input("dv-zone-select", "n_clicks"),
        State("dv-zone-x", "value"),
        State("dv-zone-y", "value"),
        State("dv-zone-z", "value"),
        State(FILTER_STATE_ID, "data"),
        prevent_initial_call=True,
    )
    def _select_zone(_n, x_range, y_range, z_range, filter_data):
        bounds = assemble_zone_bounds(x_range, y_range, z_range)
        ids = store.tracks_in_zone(bounds, scene=rail_scene(filter_data))
        if not ids:
            return no_update
        # Cross-filter only — the zone selection no longer launches napari.
        return [str(t) for t in ids]

    # The rail button sends the main chart's selection to napari: its tracks, or one
    # untracked object focused by its label. napari shows one scene, so with All scenes
    # active the button is disabled (_napari_button_state); a stray click pushes the one
    # scene the selected points name, or says why it cannot.
    @callback(
        Output("dv-napari-btn", "n_clicks"),
        Output(NOTICE_ID, "children", allow_duplicate=True),
        Output(NOTICE_ID, "hide", allow_duplicate=True),
        Input("dv-napari-btn", "n_clicks"),
        State("dv-chart", "selectedData"),
        State(FILTER_STATE_ID, "data"),
        prevent_initial_call=True,
    )
    def _send_to_napari(_n, selected, filter_data):
        _cb_log("_send_to_napari")
        rail = rail_scene(filter_data)
        named = [point_scene(p) for p in _points(selected)]
        refusal = napari_scene_refusal(rail, scenes, named)
        if refusal:
            return 0, *notice(refusal)
        scene = napari_push_scene(rail, scenes, named)
        track_ids = selection_to_track_ids(selected)
        keys = [] if track_ids else selection_to_object_keys(selected, scene)
        # vctx.push_to_napari routes a multi-project scene to its own project.
        if len(keys) == 1:
            _, timepoint, object_id = keys[0]
            vctx.push_to_napari(scene, [], timepoint=timepoint, zoom=True, select_cell=True, object_id=object_id)
        else:
            vctx.push_to_napari(scene, track_ids)
        return 0, no_update, no_update

    # The ONE writer of the button's state (the rail's hint under it says why it is off).
    @callback(
        Output("dv-napari-btn", "disabled"),
        Output("dv-napari-btn", "children"),
        Output("dv-napari-hint", "style"),
        Input(FILTER_STATE_ID, "data"),
    )
    def _napari_button_state(filter_data):
        state = vctx.filter_state(filter_data)
        scene = _normalize_dropdown(state.scene) if state is not None else None
        disabled, label = napari_button_props(scene, scenes, state is not None)
        return disabled, label, ({} if disabled else {"display": "none"})

    # A DOUBLE-click on a data point launches/focuses napari for THAT point (single
    # clicks only filter). The clientside dblclick listener writes {panel, n} to
    # dv-napari-dblclick; the panel's clickData (set by the preceding click) gives
    # the point. Primary chart vs an extra panel are resolved by the panel id.
    @callback(
        Output("dv-napari-dblclick-sink", "data"),
        Output("dv-dblclick-highlight", "data"),
        Output(NOTICE_ID, "children", allow_duplicate=True),
        Output(NOTICE_ID, "hide", allow_duplicate=True),
        Input("dv-napari-dblclick", "data"),
        State("dv-chart", "clickData"),
        State("dv-x", "value"),
        State({"type": "dv-panel-graph", "panel": ALL}, "clickData"),
        State({"type": "dv-panel-graph", "panel": ALL}, "id"),
        State(FILTER_STATE_ID, "data"),
        prevent_initial_call=True,
    )
    def _napari_on_dblclick(sig, chart_click, x_field, panel_clicks, panel_ids, filter_data):
        _dblclick_diag(cfg, f"_napari_on_dblclick FIRED: sig={sig} chart_clickData_is_None={chart_click is None}")
        if not sig:
            return no_update, no_update, no_update, no_update
        panel = sig.get("panel")
        # Resolve the clicked point from whichever panel fired. The highlight is the
        # SAME {track_id, timepoint} regardless of which plot was double-clicked — it
        # is cast to EVERY plot by apply_dblclick_highlight, which re-locates the
        # point in each plot's own axes. (x_field=None for an extra panel: its
        # timepoint comes from the point's customdata[1].)
        if panel == PRIMARY_CHART_PANEL_ID:
            click, xf = chart_click, x_field
        else:
            click, xf = panel_click_payload(panel, panel_ids, panel_clicks), None
        track_id, timepoint = click_to_track_and_timepoint(click, xf)
        rail = rail_scene(filter_data)
        # The rail's scene, or under All scenes the one the point names (its project's,
        # in a comparison), so the router opens the point's own project and scene.
        points = _points(click)
        named = [point_scene(points[0])] if points else []
        scene = napari_push_scene(rail, scenes, named)
        # An untracked point (a plate object) is focused by its label instead of a track.
        focus = click_object_focus(click, scene) if track_id is None else None
        _dblclick_diag(
            cfg,
            f"_napari_on_dblclick resolved: panel={panel} track={track_id} tp={timepoint} object={focus} scene={scene}",
        )
        if track_id is None and focus is None:
            return no_update, no_update, no_update, no_update
        refusal = napari_scene_refusal(rail, scenes, named)
        if refusal:
            return no_update, no_update, *notice(refusal)
        if focus is not None:
            vctx.push_to_napari(
                scene,
                [],
                timepoint=focus["timepoint"],
                zoom=True,
                select_cell=True,
                object_id=focus["object_id"],
            )
            return no_update, no_update, no_update, no_update
        vctx.push_to_napari(scene, [int(track_id)], timepoint=timepoint, zoom=True, select_cell=True)
        return no_update, build_dblclick_highlight(click, xf), no_update, no_update

    # F31: a box/lasso selection on the MAIN chart cross-filters every panel — set
    # the shared dv-tracks to the lassoed track(s) and push them to napari. With
    # dragmode="select" a single point CLICK also fires selectedData, so we act
    # only on a GENUINE multi-track box/lasso (>1 distinct track); a single-point
    # focus is left to _isolate_on_click (which adds the clicked timepoint + zoom).
    # An empty lasso is guarded (no_update) so it never blanks every plot.
    @callback(
        Output("dv-tracks", "value", allow_duplicate=True),
        Input("dv-chart", "selectedData"),
        prevent_initial_call=True,
    )
    def _on_select(selected):
        _cb_log("_on_select")
        track_ids = selection_to_track_ids(selected)
        if len(track_ids) <= 1:
            return no_update
        # Cross-filter only — a lasso/box selection no longer launches napari.
        return [str(t) for t in track_ids]

    def object_selection_outputs(selected, source: str, scene: str | None):
        """dv-object-keys and notice outputs for a chart's ``selectedData`` (no_update for a click)."""
        if not is_box_or_lasso(selected):
            return no_update, no_update, no_update
        keys = selection_to_object_keys(selected, napari_push_scene(scene, scenes))
        payload = object_keys_payload(keys, source)
        if payload is None:
            return no_update, no_update, no_update
        return payload, *notice(capped_notice(len(keys)))

    # P1-13: a box/lasso on the MAIN chart writes the selected objects' keys to
    # dv-object-keys (tracked or not; tracked selections ALSO set dv-tracks above).
    # A click (selectedData without a range or lasso path) is not an object selection,
    # and an empty or keyless selection leaves the current one alone.
    @callback(
        Output(OBJECT_KEYS_ID, "data", allow_duplicate=True),
        Output(NOTICE_ID, "children", allow_duplicate=True),
        Output(NOTICE_ID, "hide", allow_duplicate=True),
        Input("dv-chart", "selectedData"),
        State(FILTER_STATE_ID, "data"),
        prevent_initial_call=True,
    )
    def _object_keys_from_chart(selected, filter_data):
        _cb_log("_object_keys_from_chart")
        return object_selection_outputs(selected, "chart", rail_scene(filter_data))

    # P1-13: the same for a box/lasso on any EXTRA graph panel; the source is its panel id.
    @callback(
        Output(OBJECT_KEYS_ID, "data", allow_duplicate=True),
        Output(NOTICE_ID, "children", allow_duplicate=True),
        Output(NOTICE_ID, "hide", allow_duplicate=True),
        Input({"type": "dv-panel-graph", "panel": ALL}, "selectedData"),
        State(FILTER_STATE_ID, "data"),
        prevent_initial_call=True,
    )
    def _object_keys_from_panels(_selections, filter_data):
        _cb_log("_object_keys_from_panels")
        trigger = ctx.triggered[0] if ctx.triggered else None
        selected = trigger.get("value") if isinstance(trigger, dict) else None
        panel = ctx.triggered_id.get("panel") if isinstance(ctx.triggered_id, dict) else None
        return object_selection_outputs(selected, str(panel), rail_scene(filter_data))

    # P1-13: an embedding panel's box/lasso (dv-embed-selection) writes its object keys;
    # its tracks go to dv-tracks when they are all in the scene the rail shows (track ids
    # are numbered per scene). The panel's Clear removes a selection it wrote, and the
    # tracks it set (EMBED_TRACKS_ID) unless another control has changed dv-tracks since.
    # The panel already caps the keys it sends; n_keys counts the whole selection for the label.
    @callback(
        Output(OBJECT_KEYS_ID, "data", allow_duplicate=True),
        Output("dv-tracks", "value", allow_duplicate=True),
        Output(NOTICE_ID, "children", allow_duplicate=True),
        Output(NOTICE_ID, "hide", allow_duplicate=True),
        Output(EMBED_TRACKS_ID, "data"),
        Input("dv-embed-selection", "data"),
        State(OBJECT_KEYS_ID, "data"),
        State(FILTER_STATE_ID, "data"),
        State("dv-tracks", "value"),
        State(EMBED_TRACKS_ID, "data"),
        prevent_initial_call=True,
    )
    def _object_keys_from_embedding(payload, current, filter_data, current_tracks, owned_tracks):
        _cb_log("_object_keys_from_embedding")
        if not payload:
            cleared = isinstance(current, dict) and current.get("source") == "embedding"
            released = releases_embedding_tracks(current_tracks, owned_tracks)
            return (
                None if cleared else no_update,
                [] if released else no_update,
                no_update,
                no_update,
                None if owned_tracks else no_update,
            )
        keys = embedding_object_keys(payload)
        total = max(len(keys), _as_int(payload.get("n_keys")) or 0)
        tracks = embedding_selection_track_ids(payload, rail_scene(filter_data), scenes)
        return (
            object_keys_payload(keys, "embedding", total=total) or no_update,
            tracks or no_update,
            *notice(capped_notice(total)),
            tracks or no_update,
        )

    # F31: a box/lasso selection on ANY EXTRA palette panel (scatter/line/trellis/
    # scatter3d/lineage) cross-filters every panel — its lassoed track(s) become the
    # shared dv-tracks and are pushed to napari. Empty selections are guarded so a
    # stray empty lasso never blanks all the plots.
    @callback(
        Output("dv-tracks", "value", allow_duplicate=True),
        Input({"type": "dv-panel-graph", "panel": ALL}, "selectedData"),
        prevent_initial_call=True,
    )
    def _on_panel_select(selections):
        _cb_log("_on_panel_select")
        trigger = ctx.triggered[0] if ctx.triggered else None
        selected = trigger.get("value") if isinstance(trigger, dict) else None
        track_ids = selection_to_track_ids(selected)
        if not track_ids:
            return no_update
        # Cross-filter only — napari is driven by a double-click.
        return [str(t) for t in track_ids]

    # F57: clicking a single POINT in ANY extra palette panel (line / scatter /
    # line+markers / trellis / scatter3d) isolates that track — set the shared
    # dv-tracks to the clicked track id and push it to napari (the backend
    # clickmode="event+select" fix makes trellis/scatter3d single clicks emit
    # clickData). Extra panels are read-only, so unlike the main chart this maps
    # straight to the clicked track without the click-timepoint zoom; the scatter3d
    # focus is handled separately by _focus_lineage_from_panel. An empty/unmatched
    # click is guarded (no_update) so it never blanks every plot.
    @callback(
        Output("dv-tracks", "value", allow_duplicate=True),
        Input({"type": "dv-panel-graph", "panel": ALL}, "clickData"),
        State({"type": "dv-panel-graph", "panel": ALL}, "id"),
        prevent_initial_call=True,
    )
    def _isolate_on_panel_click(clicks, graph_ids):
        _cb_log("_isolate_on_panel_click")
        trigger = ctx.triggered_id
        panel = trigger.get("panel") if isinstance(trigger, dict) else None
        track_ids = panel_click_to_track_ids(panel, graph_ids, clicks)
        if not track_ids:
            return no_update
        # Filter only — napari is driven by a double-click (not a single click).
        return [str(t) for t in track_ids]

    @callback(
        Output("dv-tracks", "value", allow_duplicate=True),
        Input("dv-chart", "clickData"),
        State("dv-x", "value"),
        prevent_initial_call=True,
    )
    def _isolate_on_click(click, x_field):
        # A SINGLE click isolates that track in the plots (set dv-tracks) but does
        # NOT launch/focus napari — so the user can freely select/filter. napari is
        # driven only by a DOUBLE-click (see _napari_on_dblclick) or the explicit
        # "Send to napari" button.
        track_id, _timepoint = click_to_track_and_timepoint(click, x_field)
        _dblclick_diag(
            cfg, f"_isolate_on_click FIRED: clickData_is_None={click is None} track={track_id} tp={_timepoint}"
        )
        if track_id is None:
            return no_update
        return [str(track_id)]

    # F28: clicking a point in the scatter3d panel focuses the lineage panel on that
    # track — store the clicked track id in dv-lineage-focus so the lineage figure
    # callback zooms to its parent/daughter subtree. Only the scatter3d chart type
    # drives the focus (a 2D click is the click-isolate gesture above); the focus is
    # simply stored when the lineage panel isn't shown, applied once it is. This is
    # additive to _isolate_on_click — a scatter3d click BOTH selects the track AND
    # sets the lineage focus (separate, non-conflicting outputs).
    @callback(
        Output("dv-lineage-focus", "data", allow_duplicate=True),
        Input("dv-chart", "clickData"),
        State("dv-chart-type", "value"),
        prevent_initial_call=True,
    )
    def _focus_lineage_from_scatter3d(click, chart_type):
        if chart_type != "scatter3d":
            return no_update
        track_id = scatter3d_click_to_track(click)
        if track_id is None:
            return no_update
        return track_id

    # F28: a click on an EXTRA scatter3d panel likewise focuses the lineage on the
    # clicked track. Extra panels are read-only, so their clickData maps straight to
    # a focus (no click-isolate). Guarded against empty/typeless clicks.
    @callback(
        Output("dv-lineage-focus", "data", allow_duplicate=True),
        Input({"type": "dv-panel-graph", "panel": ALL}, "clickData"),
        State("dv-panels", "data"),
        State({"type": "dv-panel-graph", "panel": ALL}, "id"),
        prevent_initial_call=True,
    )
    def _focus_lineage_from_panel(_clicks, panels, graph_ids):
        trigger = ctx.triggered_id
        if not isinstance(trigger, dict):
            return no_update
        panel_id = str(trigger.get("panel"))
        if panel_type_map(panels).get(panel_id) != "scatter3d":
            return no_update
        # Find the clicked panel's clickData payload by matching its id.
        click = None
        for gid, value in zip(graph_ids or [], _clicks or [], strict=False):
            if str(gid.get("panel")) == panel_id:
                click = value
                break
        track_id = scatter3d_click_to_track(click)
        if track_id is None:
            return no_update
        return track_id

    # F6: "Add neighbours" expands the current track selection with the K
    # spatially-nearest tracks (KNN on per-track centroids). The expanded set is
    # written back to dv-tracks (cross-filtering every plot) and pushed to napari.
    @callback(
        Output("dv-tracks", "value", allow_duplicate=True),
        Input("dv-nn-add", "n_clicks"),
        State("dv-tracks", "value"),
        State("dv-nn-k", "value"),
        State(FILTER_STATE_ID, "data"),
        prevent_initial_call=True,
    )
    def _add_nearest_neighbours(_n, tracks, k, filter_data):
        seeds = [int(t) for t in (tracks or [])]
        if not seeds:
            return no_update
        kk = int(k) if k and k > 0 else 5
        neighbours: list[int] = []
        for seed in seeds:
            neighbours.extend(store.nearest_neighbor_tracks(seed, k=kk, scene=rail_scene(filter_data)))
        expanded = merge_track_selection(tracks, neighbours)
        # Cross-filter only — adding neighbours no longer launches napari.
        return expanded

    # F6 (reverse channel): poll selection.json so a selection made in the napari
    # 3D viewer drives the dashboard plots. When napari writes a NEW selection
    # (seq advanced), apply those track ids to dv-tracks (which cross-filters all
    # plots). The seq store guards against re-applying an already-handled command.
    @callback(
        Output("dv-tracks", "value", allow_duplicate=True),
        Output("dv-napari-seq", "data"),
        Input("dv-napari-poll", "n_intervals"),
        State("dv-napari-seq", "data"),
        prevent_initial_call=True,
    )
    def _poll_napari_selection(_n, last_seq):
        if not cfg.project_root or not cfg.session_id:
            return no_update, last_seq
        from bfs2.visualization import ipc

        command = ipc.read_selection(cfg.project_root, cfg.session_id)
        ids, new_seq = apply_incoming_selection(command, int(last_seq or 0))
        if ids is None:
            # No new selection: keep dv-tracks but advance the seq past any
            # non-selection command so it isn't re-read every interval.
            return no_update, new_seq
        return ids, new_seq

    # Double-click->napari trigger for the PRIMARY chart. Plotly consumes the DOM
    # 'dblclick' on the plot area, so a document listener never fires for a point
    # double-click (root cause of the regression). Instead we detect two clickData
    # events on the SAME point within 500 ms — the signal Plotly DOES emit on each
    # click — and write dv-napari-dblclick, which fires _napari_on_dblclick (it then
    # reads dv-chart.clickData, i.e. the just-clicked point, and focuses napari).
    clientside_callback(
        """
        function(clickData) {
            if (!clickData || !clickData.points || !clickData.points.length) {
                return window.dash_clientside.no_update;
            }
            var p = clickData.points[0];
            var key = [p.curveNumber, p.pointNumber, p.pointIndex, p.x, p.y].join(':');
            var now = Date.now();
            var st = window.__bfsDvClick || {t: 0, key: null, n: 0};
            if (key === st.key && (now - st.t) < 500) {
                var n = (st.n || 0) + 1;
                window.__bfsDvClick = {t: 0, key: null, n: n};  // reset: a 3rd click is a fresh single
                return {panel: '__PRIMARY_CHART_PANEL_ID__', n: n};
            }
            window.__bfsDvClick = {t: now, key: key, n: (st.n || 0)};
            return window.dash_clientside.no_update;
        }
        """.replace("__PRIMARY_CHART_PANEL_ID__", PRIMARY_CHART_PANEL_ID),
        Output("dv-napari-dblclick", "data"),
        Input("dv-chart", "clickData"),
        prevent_initial_call=True,
    )

    # Sibling double-click detector for the EXTRA panels (the detector above only
    # watches the primary dv-chart). Same two-clicks-within-500ms rule on each
    # panel's clickData, keyed by panel id (resolved from the triggered prop_id), so
    # a double-click on ANY panel fires dv-napari-dblclick -> napari focus + the
    # cast-to-all-plots highlight. allow_duplicate: shares the Output with the
    # primary detector.
    clientside_callback(
        """
        function(clickDatas) {
            var ctx = window.dash_clientside.callback_context;
            var trig = ctx && ctx.triggered && ctx.triggered[0];
            if (!trig || !trig.value) { return window.dash_clientside.no_update; }
            var panel = null;
            try {
                var idStr = trig.prop_id.slice(0, trig.prop_id.lastIndexOf('.'));
                panel = String(JSON.parse(idStr).panel);
            } catch (e) { return window.dash_clientside.no_update; }
            var cd = trig.value;
            if (!cd || !cd.points || !cd.points.length) { return window.dash_clientside.no_update; }
            var p = cd.points[0];
            var key = panel + ':' + [p.curveNumber, p.pointNumber, p.pointIndex, p.x, p.y].join(':');
            var now = Date.now();
            var st = window.__bfsPanelClick || {t: 0, key: null, n: 0};
            if (key === st.key && (now - st.t) < 500) {
                var n = (st.n || 0) + 1;
                window.__bfsPanelClick = {t: 0, key: null, n: n};
                return {panel: panel, n: n};
            }
            window.__bfsPanelClick = {t: now, key: key, n: (st.n || 0)};
            return window.dash_clientside.no_update;
        }
        """,
        Output("dv-napari-dblclick", "data", allow_duplicate=True),
        Input({"type": "dv-panel-graph", "panel": ALL}, "clickData"),
        prevent_initial_call=True,
    )

    @callback(Output("dv-heartbeat", "n_intervals"), Input("dv-heartbeat", "n_intervals"))
    def _heartbeat(n):
        _emit_heartbeat(cfg)
        return n

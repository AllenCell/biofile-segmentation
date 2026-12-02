"""The rail's Projects section and the rest of the multi-project viewer wiring (P3-11).

A viewer opened on several projects (``bfs data_viewer --project_roots A;B``, a saved
workspace, or Streamlit's "Compare projects") reads one
:class:`~bfs2.analytics.multi_store.MultiProjectDataStore`. This module is what the
rail adds for it:

- the **Projects** section: a ``dv-datasets`` MultiSelect of the store's datasets,
  all ticked by default. The filter-state collector reads it into
  ``FilterState.datasets`` and the filter builder into ``FilterSpec.datasets``
  (ticking every project, or none, is no filter at all). For one project the
  section is parked hidden with an empty selection, so its id is always in the
  layout;
- the composite ``<dataset_id>::<scene>`` scene values the store lists, labelled
  ``<project> :: <scene>`` (:func:`scene_labels`);
- the ``Dataset`` colour (the store's ``dataset_name`` column, the default colour
  of a multi-project viewer);
- napari routing: a click on a composite scene opens napari on THAT project's
  images and masks (:func:`napari_pusher`), with a napari session per project.

It also refreshes the Projects options when the launcher swaps the store in place
(a "Compare projects" update from Streamlit): the heartbeat sees the store's
generation change and bumps ``dv-store-rev``, which every view re-queries on. In
the same response it resets a rail picker and removes a filter row on a column the
new store dropped (``rail.rebuild_resets``).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from bfs2.analytics.workspace import SCENE_SEPARATOR
from bfs2.ui.dashboard.context import DashboardConfig, ViewerContext
from bfs2.ui.dashboard.modes import ALL_SCENES

__all__ = [
    "DATASETS_ID",
    "DATASET_COLOR_COLUMN",
    "STORE_GEN_ID",
    "components",
    "dataset_options",
    "default_color",
    "default_datasets",
    "is_multi_project",
    "napari_pusher",
    "project_napari_config",
    "rebase_dirs",
    "register",
    "scene_after_dataset_change",
    "scene_labels",
    "store_generation",
    "with_dataset_colour",
]

log = logging.getLogger(__name__)

#: The Projects MultiSelect (its value is ``FilterState.datasets``).
DATASETS_ID = "dv-datasets"
#: The store generation the page last refreshed for (see :func:`store_generation`).
STORE_GEN_ID = "dv-store-gen"
#: The column a multi-project viewer colours by: each row's project display name.
DATASET_COLOR_COLUMN = "dataset_name"


def is_multi_project(store: Any) -> bool:
    """True when ``store`` (or the store behind a ``_StoreProxy``) holds several projects."""
    return callable(getattr(store, "datasets", None)) and callable(getattr(store, "dataset_labels", None))


def dataset_options(store: Any) -> list[dict[str, str]]:
    """``dv-datasets`` data: ``{"value": dataset_id, "label": display name}`` in workspace order (pure)."""
    if not is_multi_project(store):
        return []
    labels = store.dataset_labels()
    return [{"value": d, "label": str(labels.get(d) or d)} for d in store.datasets()]


def default_datasets(store: Any) -> list[str]:
    """Every dataset ticked: the Projects selector's opening value (``[]`` for one project)."""
    return [o["value"] for o in dataset_options(store)]


def default_color(store: Any, fallback: str | None) -> str | None:
    """The opening Color: the project of each row in a multi-project viewer, else ``fallback``."""
    return DATASET_COLOR_COLUMN if is_multi_project(store) else fallback


def with_dataset_colour(config: dict, store: Any) -> dict:
    """A mode's default view coloured by Dataset when ``store`` holds several projects (pure).

    The view mode's built-in default picks a colour for one project (the classes,
    or none); a comparison opens on the project of each row instead.
    """
    if not is_multi_project(store):
        return config
    filters = dict(config.get("filters") or {})
    filters["color_by"] = DATASET_COLOR_COLUMN
    return {**config, "filters": filters}


def scene_labels(store: Any) -> dict[str, str]:
    """``{scene value: label}`` for the scene picker; ``{}`` (labels = values) for one project."""
    labels = getattr(store, "scene_labels", None)
    return dict(labels()) if callable(labels) else {}


def store_generation(store: Any) -> int:
    """How many times the launcher has swapped the store in place (0 when it cannot swap)."""
    return int(getattr(store, "generation", 0) or 0)


def scene_after_dataset_change(scene: Any, scene_values: Sequence[Any], datasets: Sequence[str] | None) -> str | None:
    """The scene to switch to when the Projects selection drops the current scene's project (pure).

    ``None`` keeps the scene: it is not a composite value, its project is still
    ticked, or nothing is ticked (every project shows). Otherwise "All scenes"
    when the picker offers it, else the first scene of a ticked project.
    """
    if not isinstance(scene, str) or SCENE_SEPARATOR not in scene or not datasets:
        return None
    picked = set(datasets)
    if scene.partition(SCENE_SEPARATOR)[0] in picked:
        return None
    if ALL_SCENES in scene_values:
        return ALL_SCENES
    return next(
        (v for v in scene_values if isinstance(v, str) and v.partition(SCENE_SEPARATOR)[0] in picked),
        None,
    )


# --------------------------------------------------------------------------- napari


def rebase_dirs(dirs: Iterable[str], roots: Sequence[str | Path], target: str | Path) -> list[str]:
    """``dirs`` moved onto project ``target`` (pure).

    A relative directory is taken relative to the project; an absolute one inside
    any of ``roots`` keeps its path relative to that root (the projects of a
    comparison share the pipeline's folder layout). Directories that end up
    missing from ``target`` are dropped, so napari never opens another project's
    images by mistake; an absolute directory outside every root is dropped too.
    """
    target_path = Path(target)
    root_paths = [Path(r) for r in roots]
    out: list[str] = []
    for d in dirs:
        path = Path(d)
        rel: Path | None = None
        if not path.is_absolute():
            rel = path
        else:
            for root in root_paths:
                try:
                    rel = path.relative_to(root)
                    break
                except ValueError:
                    continue
        if rel is None:
            continue
        candidate = target_path / rel
        if candidate.exists():
            out.append(candidate.as_posix())
    return list(dict.fromkeys(out))


def project_napari_config(cfg: DashboardConfig, entry: Any, index: int, roots: Sequence[str | Path]) -> DashboardConfig:
    """The :class:`DashboardConfig` napari opens ``entry`` (a ``ProjectEntry``) with.

    Its own project root, its own napari session (``<session>-p<index>``, so each
    project keeps its own window), and its image/mask folders: the entry's own
    when the workspace names them, else the launch folders rebased onto it
    (:func:`rebase_dirs`).
    """
    image_dirs = [str(d) for d in entry.image_dirs] or rebase_dirs(cfg.image_dirs, roots, entry.root)
    mask_dirs = [str(d) for d in entry.mask_dirs] or rebase_dirs(cfg.mask_dirs, roots, entry.root)
    return DashboardConfig(
        project_root=Path(entry.root).as_posix(),
        session_id=f"{cfg.session_id}-p{index}" if cfg.session_id else "",
        source_type=entry.source_type or cfg.source_type,
        image_dirs=image_dirs,
        mask_dirs=mask_dirs,
        mode=cfg.mode,
    )


def napari_pusher(cfg: DashboardConfig, store: Any, push: Callable[..., None] | None = None) -> Callable[..., None]:
    """``ViewerContext.push_to_napari``: ``push`` bound to ``cfg``, routed per project in a multi-project viewer.

    ``push`` defaults to ``selection._push_to_napari``. For one project the result
    is exactly ``partial(push, cfg)``. For several, a composite scene opens napari
    on that scene's project (:func:`project_napari_config`, one config per project
    for the viewer's life so napari's launch guard holds); a call without a
    composite scene has no project to open and is dropped with a warning. Every
    caller passes one: the rail's scene, or the clicked point's, whose customdata
    carries ``<dataset_id>::<scene>`` (``track_plots.point_scenes``).
    """
    if push is None:
        from bfs2.ui.dashboard.selection import _push_to_napari

        push = _push_to_napari
    if not is_multi_project(store):
        return partial(push, cfg)
    configs: dict[str, DashboardConfig] = {}
    lock = threading.Lock()

    def _route(scene: Any, track_ids: list[int], *args: Any, **kwargs: Any) -> None:
        dataset, _, key = scene.partition(SCENE_SEPARATOR) if isinstance(scene, str) else ("", "", "")
        entries = list(store.entries)
        ids = [e.dataset_id for e in entries]
        if not key or dataset not in ids:
            log.warning("napari push dropped: %r names no project of this comparison (%s)", scene, ids)
            return
        with lock:
            pcfg = configs.get(dataset)
            if pcfg is None:
                index = ids.index(dataset)
                pcfg = project_napari_config(cfg, entries[index], index, [e.root for e in entries])
                configs[dataset] = pcfg
        push(pcfg, key, track_ids, *args, **kwargs)

    return _route


# --------------------------------------------------------------------------- layout + callbacks


def components(vctx: ViewerContext) -> list:
    """The Projects section's controls: the ``dv-datasets`` MultiSelect and its summary line."""
    import dash_mantine_components as dmc

    store = vctx.store
    options = dataset_options(store)
    counts = store.dataset_row_counts() if options else {}
    summary = (
        f"{len(options)} projects · {sum(counts.values()):,} objects. Untick a project to leave it out of every view."
        if options
        else ""
    )
    return [
        dmc.MultiSelect(
            id=DATASETS_ID,
            label="Projects",
            data=options,
            value=[o["value"] for o in options],
            placeholder="All projects",
            clearable=True,
            searchable=True,
            hidePickedOptions=False,
        ),
        dmc.Text(summary, id="dv-datasets-summary", size="xs", c="dimmed"),
    ]


def hidden_components(vctx: ViewerContext) -> list:
    """The store generation the page last refreshed for (non-visual; goes in the hidden container)."""
    from dash import dcc

    return [dcc.Store(id=STORE_GEN_ID, data=store_generation(vctx.store))]


def register(app, vctx: ViewerContext) -> None:
    """Register the Projects callbacks: scene reset on a dropped project, and the in-place store swap refresh."""
    from dash import Input, Output, State, callback, no_update

    store = vctx.store

    @callback(
        Output("dv-scene", "value", allow_duplicate=True),
        Input(DATASETS_ID, "value"),
        State("dv-scene", "value"),
        State("dv-scene", "data"),
        prevent_initial_call=True,
    )
    def _scene_follows_projects(datasets, scene, scene_data):
        values = [o.get("value") for o in (scene_data or []) if isinstance(o, Mapping)]
        replacement = scene_after_dataset_change(scene, values, datasets)
        return no_update if replacement is None else replacement

    # rail imports this module, so its rebuild resets are imported here.
    from bfs2.ui.dashboard.rail import rebuild_reset_outputs, rebuild_reset_states, rebuild_resets

    # A launcher swap ("Update Data Viewer" on another project, or after a plate map
    # was edited outside the viewer) can drop a column a rail picker or a filter row
    # names: they are reset or removed in the response that bumps dv-store-rev, as
    # the rail's own rebuilds do, or every view queried the dropped column.
    reset_outputs = rebuild_reset_outputs()

    @callback(
        Output(DATASETS_ID, "data"),
        Output(DATASETS_ID, "value"),
        Output(STORE_GEN_ID, "data"),
        Output("dv-store-rev", "data", allow_duplicate=True),
        *reset_outputs,
        Input("dv-heartbeat", "n_intervals"),
        State(STORE_GEN_ID, "data"),
        State("dv-store-rev", "data"),
        *rebuild_reset_states(),
        prevent_initial_call=True,
    )
    def _refresh_on_store_swap(_n, seen, rev, *states):
        generation = store_generation(store)
        if seen == generation:
            return (no_update,) * (4 + len(reset_outputs))
        options = dataset_options(store)
        resets = rebuild_resets(store, states, clear_note=False)
        return options, [o["value"] for o in options], generation, int(rev or 0) + 1, *resets

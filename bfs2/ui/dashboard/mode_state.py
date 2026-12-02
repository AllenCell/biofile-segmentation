"""The view mode at runtime: the store's dataset traits, the resolved mode and the ``dv-mode-resolved`` contract.

:mod:`bfs2.ui.dashboard.modes` holds the pure per-mode rules; this module connects
them to the viewer and the store's
:meth:`~bfs2.analytics.store_queries.StoreQueriesMixin.dataset_traits`:

- :func:`resolve_viewer_mode` applies ``--mode`` > the project's saved setting >
  auto, and :func:`choose_viewer_mode` persists a choice from the header's mode Select
  in ``<project>/.data_viewer/viewer_settings.json`` (Auto deletes it);
- :func:`mode_store_data` is the ``dv-mode-resolved`` store every mode-aware
  callback reads: ``mode``, ``auto_mode``, ``source``, ``dims``, ``label``,
  ``subtitle``, ``notices`` and ``visible`` (the rail visibility map of
  :func:`~bfs2.ui.dashboard.modes.field_visibility`, keyed by ``RAIL_KEYS``).

Nothing here imports Dash, so every rule unit-tests on plain data.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any

from bfs2.analytics.dataset_traits import DatasetTraits
from bfs2.analytics.presets import load_viewer_settings, save_viewer_settings
from bfs2.ui.dashboard.modes import (
    AUTO_MODE,
    MODE_SPECS,
    VIEW_MODES,
    AxisContext,
    ResolvedMode,
    ViewMode,
    allowed_panel_types,
    field_visibility,
    mode_unavailable_reason,
    resolve_mode,
    subtitle_text,
)

__all__ = [
    "MODE_SETTING_KEY",
    "addable_panel_types",
    "choose_viewer_mode",
    "lineage_allowed",
    "mode_axis_context",
    "mode_from_store",
    "mode_select_value",
    "mode_store_data",
    "palette_item_props",
    "resolve_viewer_mode",
]

# The viewer_settings.json key holding the persisted view-mode override.
MODE_SETTING_KEY = "mode"

_HIDDEN = {"display": "none"}


def resolve_viewer_mode(cli_mode: str | None, project_root: str, traits: DatasetTraits) -> ResolvedMode:
    """The launch mode: ``--mode`` > ``viewer_settings.json``'s ``mode`` > detected from ``traits``."""
    persisted = load_viewer_settings(project_root).get(MODE_SETTING_KEY)
    return resolve_mode(cli_mode, persisted if isinstance(persisted, str) else None, traits)


def choose_viewer_mode(choice: str | None, project_root: str, traits: DatasetTraits) -> ResolvedMode:
    """Apply a choice from the header's mode Select and persist it for the project.

    A mode the data can fill is saved as the project's override; ``"auto"`` (or an
    empty choice) deletes the override. A mode the data cannot fill, or an unknown
    one, is not saved, and the detected mode applies with a notice.
    """
    value = str(choice or "").strip().lower()
    if value not in ("", AUTO_MODE) and (value not in VIEW_MODES or mode_unavailable_reason(value, traits)):
        return resolve_mode(value, None, traits)
    persisted = None if value in ("", AUTO_MODE) else value
    settings = load_viewer_settings(project_root)
    if persisted:
        settings[MODE_SETTING_KEY] = persisted
    else:
        settings.pop(MODE_SETTING_KEY, None)
    save_viewer_settings(project_root, settings)
    return resolve_mode(None, persisted, traits)


def mode_store_data(resolved: ResolvedMode, traits: DatasetTraits) -> dict[str, Any]:
    """The ``dv-mode-resolved`` store data for ``resolved`` (JSON-serializable)."""
    spec = resolved.spec
    return {
        "mode": resolved.mode,
        "auto_mode": resolved.auto_mode,
        "source": resolved.source,
        "dims": resolved.dims,
        "label": spec.label,
        "subtitle": subtitle_text(spec, traits),
        "notices": list(resolved.notices),
        "visible": field_visibility(spec, traits),
    }


def mode_select_value(resolved: ResolvedMode) -> str:
    """The header mode Select's value: ``"auto"`` unless an override is in force."""
    return AUTO_MODE if resolved.source == "auto" else resolved.mode


def mode_from_store(data: Any, fallback: ViewMode) -> ViewMode:
    """The mode named by ``dv-mode-resolved`` data, else ``fallback`` (the launch mode)."""
    value = data.get("mode") if isinstance(data, Mapping) else None
    return next((m for m in VIEW_MODES if m == value), fallback)


def addable_panel_types(mode: ViewMode, traits: DatasetTraits, registered: Collection[str]) -> set[str]:
    """Panel types the Add-panel menu lets the user add in ``mode`` (listed and enabled)."""
    options = allowed_panel_types(MODE_SPECS[mode], traits, registered)
    return {str(o["value"]) for o in options if not o.get("disabled")}


def lineage_allowed(mode: ViewMode, traits: DatasetTraits) -> bool:
    """Whether ``mode`` shows the lineage panel; elsewhere it is parked hidden."""
    return "lineage" in addable_panel_types(mode, traits, ("lineage",))


def palette_item_props(
    mode: ViewMode, traits: DatasetTraits, ptypes: Sequence[str], registered: Collection[str]
) -> list[dict[str, Any]]:
    """``style`` / ``disabled`` / ``children`` for each Add-panel MenuItem in ``ptypes`` order.

    A type outside the mode is hidden; a type the mode offers but the data cannot
    feed is shown disabled with the reason as its label.
    """
    options = {str(o["value"]): o for o in allowed_panel_types(MODE_SPECS[mode], traits, registered)}
    props: list[dict[str, Any]] = []
    for ptype in ptypes:
        opt = options.get(ptype)
        if opt is None:
            props.append({"style": dict(_HIDDEN), "disabled": True, "children": ptype})
        else:
            props.append({"style": {}, "disabled": bool(opt.get("disabled")), "children": str(opt["label"])})
    return props


def _first(value: str | Iterable[str] | None) -> str | None:
    if value is None or isinstance(value, str):
        return value or None
    return next((v for v in value if v), None)


def mode_axis_context(
    mode: ViewMode,
    traits: DatasetTraits,
    numeric_cols: Iterable[str],
    category_cols: Iterable[str] = (),
    *,
    y: str | Iterable[str] | None = None,
    last_numeric_x: str | None = None,
) -> AxisContext:
    """The :func:`~bfs2.ui.dashboard.modes.resolve_axes` context for ``mode`` on this data.

    ``y`` may be the rail's Y list (its first entry is the primary Y a scatter X
    avoids); ``last_numeric_x`` is the X a switch back to a scatter restores.
    """
    return AxisContext.from_traits(
        mode, traits, numeric_cols, category_cols=category_cols, y=_first(y), last_numeric_x=last_numeric_x
    )

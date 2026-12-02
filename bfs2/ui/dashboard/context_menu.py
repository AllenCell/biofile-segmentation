"""The right-click panel menu: hovered-point metadata and per-panel config (F5/F67/F68)."""

from __future__ import annotations

from bfs2.analytics.track_plots import CHART_TYPES
from bfs2.ui.dashboard.context import (
    NONE_OPTION,
    PRIMARY_CHART_PANEL_ID,
    PRIMARY_LINEAGE_PANEL_ID,
    ViewerContext,
    _dropdown_options,
)
from bfs2.ui.dashboard.lineage_panel import LINEAGE_VIEW_OPTIONS, LINEAGE_VIEW_PARENT_DAUGHTERS
from bfs2.ui.dashboard.panels import (
    CATEGORICAL_X_TYPES,
    DISTRIBUTION_TYPES,
    PRIMARY_CHART_PANEL_TYPE,
    AxisContext,
    _normalize_bin,
    categorical_x_options,
    default_x_for_type,
    distribution_colors,
    effective_panel_config,
    merge_panel_config,
    panel_axis_seed,
    x_valid_for_type,
)

__all__ = [
    "components",
    "metadata_pairs",
    "register",
]


# Labels for the per-point customdata ROW the figure builder emits, in order:
# [track_id, timepoint, predicted_class, primary_y_value, scene_key, object_id] (the
# last two only when the frame has object ids). The right-click metadata menu (and
# any hover panel) renders the customdata against these labels.
CUSTOMDATA_LABELS = ("Track", "Timepoint", "Class", "Value", "Scene", "Object")


def metadata_pairs(customdata) -> list[tuple[str, str]]:
    """Turn a point's ``customdata`` row into ``(label, value)`` pairs (pure).

    The figure builder emits a per-point row ``[track_id, timepoint,
    predicted_class, primary_y_value]`` (track_id always first). This formats it
    against :data:`CUSTOMDATA_LABELS` for the right-click metadata menu. Robust to:
    a bare scalar (legacy ``customdata=track_id``), a short/long row (extra
    columns beyond the labels are shown as ``Field N``), and ``None``/missing
    values (rendered as an em dash). Used by the contextmenu callback to label a
    point's metadata; unit-tested without any Dash import.
    """
    if customdata is None:
        return []
    row = list(customdata) if isinstance(customdata, (list, tuple)) else [customdata]
    pairs: list[tuple[str, str]] = []
    for i, value in enumerate(row):
        label = CUSTOMDATA_LABELS[i] if i < len(CUSTOMDATA_LABELS) else f"Field {i + 1}"
        text = "—" if value is None else str(value)
        pairs.append((label, text))
    return pairs


# The right-click menu's fields, and which of them each panel type uses (the rest are
# hidden). "follow" is the Follow-rail reset; a lineage panel offers only its view mode.
CTX_FIELDS = ("type", "x", "y", "color", "xbin", "ybin", "unselected", "lineage_view", "follow")
CTX_FIELDS_BY_TYPE: dict[str, tuple[str, ...]] = {
    "scatter": ("type", "x", "y", "color", "xbin", "ybin", "follow"),
    "line": ("type", "x", "y", "color", "xbin", "ybin", "follow"),
    "line+markers": ("type", "x", "y", "color", "xbin", "ybin", "follow"),
    "trellis": ("type", "x", "y", "color", "xbin", "ybin", "follow"),
    "histogram": ("type", "y", "color", "ybin", "follow"),
    "box": ("type", "x", "y", "color", "follow"),
    "violin": ("type", "x", "y", "color", "follow"),
    "bar": ("type", "x", "y", "color", "follow"),
    "stacked_area": ("type", "x", "color", "follow"),
    "scatter3d": ("type", "color", "unselected", "follow"),
    "lineage": ("lineage_view",),
}


def color_options_for_type(chart_type: str | None, actx: AxisContext, categorical_cols: list[str]) -> list[dict]:
    """The right-click "Color by" options a panel of ``chart_type`` can use (pure).

    Distribution charts (histogram/box/violin) offer :func:`distribution_colors`;
    stacked_area stacks a category column; the rest also offer ``track_id``. A
    column that is all NULL here (``track_id`` without tracking, ``predicted_class``
    without a classifier run) is never offered.
    """
    if chart_type in DISTRIBUTION_TYPES:
        return _dropdown_options(distribution_colors(actx), include_none=True)
    cats = [c for c in categorical_cols if c != "predicted_class" or actx.class_col]
    if chart_type != "stacked_area" and actx.tracked:
        cats = ["track_id", *cats]
    return _dropdown_options(cats, include_none=True)


def _distribution_color_note(chart_type: str, color: str, allowed: list[str]) -> str:
    usable = ", ".join(allowed) if allowed else "no column"
    return f"A {chart_type} panel cannot be coloured by {color}; here it can use {usable}."


def _target_panel(panels: list[dict] | None, panel_id: str | None) -> dict | None:
    return next(
        (p for p in panels or [] if isinstance(p, dict) and panel_id is not None and str(p.get("id")) == str(panel_id)),
        None,
    )


def apply_ctx_edit(
    panels: list[dict] | None,
    panel_id: str | None,
    edit: dict,
    rail: dict | None,
    actx: AxisContext,
) -> tuple[list[dict] | None, str | None]:
    """Fold one right-click menu edit into the TARGET panel only (pure, P0-02).

    Returns ``(new_panels, note)``; ``new_panels`` is ``None`` when nothing changes.
    Every other panel is returned untouched, and the target's unedited fields stay
    unset so they keep following the rail (the old callback stamped the rail
    X/Y/Color into every panel, which froze the primary chart against the rail).

    - A value equal to what the panel already renders is a no-op: the menu is
      seeded with those values when it opens, and that echo must not pin anything.
    - ``"(none)"`` (or a cleared colour) is stored as the explicit ``"(none)"``
      override, so it applies even while the rail colours by a class.
    - Bin specs go through :func:`_normalize_bin`: a mode with no value yet stays
      unbinned instead of failing the figure callback with HTTP 500.
    - A type change also re-picks the X when the current one does not suit the new
      type (a categorical X for bar/box/violin/stacked_area, ``timepoint`` for a
      tracked line), releasing a pinned X back to the rail when the rail X suits.
    - A distribution chart coloured by a column it cannot use
      (:func:`distribution_colors`) gets a ``note``: a refused colour pick keeps
      the current colour, a type change onto such a colour pins ``(none)``.
    - Lineage (and table) panels take no axis edits.
    """
    target = _target_panel(panels, panel_id)
    if target is None:
        return None, None
    eff = effective_panel_config(target, rail)
    if eff["type"] not in CHART_TYPES:
        return None, None
    changes: dict = {}
    for key, value in (edit or {}).items():
        if key in ("x_bin", "y_bin"):
            value = _normalize_bin(value)
        elif key == "color_by":
            value = value if value not in (None, "") else NONE_OPTION
        elif key == "y":
            value = [value] if isinstance(value, str) and value else list(value or [])
        elif key == "type" and value not in CHART_TYPES:
            continue
        if value != eff.get(key):
            changes[key] = value
    if not changes:
        return None, None
    new_type = changes.get("type", eff["type"])
    if "type" in changes and not x_valid_for_type(new_type, changes.get("x", eff["x"]), actx):
        rail_x = (rail or {}).get("x")
        changes["x"] = (
            None if x_valid_for_type(new_type, rail_x, actx) else default_x_for_type(new_type, actx, eff["y"])
        )
    note = None
    usable = distribution_colors(actx)
    allowed_colors = (NONE_OPTION, *usable)
    color = changes.get("color_by", eff["color_by"])
    if new_type in DISTRIBUTION_TYPES and color not in allowed_colors:
        note = _distribution_color_note(new_type, color, usable)
        if "type" not in changes and eff["color_by"] in allowed_colors:
            # A refused colour pick: keep the colour the panel renders now.
            changes.pop("color_by", None)
        else:
            changes["color_by"] = NONE_OPTION
    if "x" in changes and changes["x"] is None and target.get("x") is None:
        changes.pop("x")  # already unset, i.e. following the rail
    if not changes:
        return None, note
    return merge_panel_config(panels, str(panel_id), changes), note


def follow_rail_panels(panels: list[dict] | None, panel_id: str | None, rail: dict | None, actx: AxisContext):
    """Clear the TARGET panel's axis overrides so it follows the rail again (pure, P0-02).

    Resets ``x``/``y``/``color_by`` (and the primary chart's type) to unset; bins and
    the per-panel classifier have no rail control and are kept. Fields the rail
    cannot drive for this panel type are re-pinned via :func:`panel_axis_seed`.
    Returns the new panel list, or ``None`` when nothing changes (or for a lineage
    or unknown panel).
    """
    target = _target_panel(panels, panel_id)
    if target is None or effective_panel_config(target, rail)["type"] not in CHART_TYPES:
        return None
    reset: dict = {"x": None, "y": None, "color_by": None}
    if str(panel_id) == PRIMARY_CHART_PANEL_ID:
        reset["type"] = PRIMARY_CHART_PANEL_TYPE
    cleared_type = effective_panel_config({**target, **reset}, rail)["type"]
    reset.update(panel_axis_seed(cleared_type, rail, actx))
    merged = merge_panel_config(panels, str(panel_id), reset)
    return None if merged == [dict(p) for p in panels or [] if isinstance(p, dict)] else merged


def ctx_menu_view(
    panel: dict | None,
    rail: dict | None,
    actx: AxisContext,
    all_cols: list[str],
    categorical_cols: list[str],
) -> dict:
    """Everything the right-click menu shows for ``panel`` (pure, P0-02).

    The panel's effective values (:func:`effective_panel_config`), the ``fields``
    its type uses (:data:`CTX_FIELDS_BY_TYPE`), and the X and colour option lists:
    categorical-X types list only group columns, and colours follow
    :func:`color_options_for_type`.

    The value the panel renders is always kept in its list, even when it is not a
    recommended option: a DMC Select clears a value missing from its data and fires
    a change, which would pin a phantom edit on the panel just by opening the menu.
    """
    eff = effective_panel_config(panel, rail)
    ptype = eff["type"]
    x_cols = categorical_x_options(ptype, actx) if ptype in CATEGORICAL_X_TYPES else list(all_cols)
    if eff["x"] and eff["x"] not in x_cols:
        x_cols.append(eff["x"])
    color_data = color_options_for_type(ptype, actx, categorical_cols)
    if eff["color_by"] not in [o["value"] for o in color_data]:
        color_data.append({"label": str(eff["color_by"]), "value": str(eff["color_by"])})
    return {
        **eff,
        "fields": CTX_FIELDS_BY_TYPE.get(ptype, ()),
        "x_data": _dropdown_options(x_cols),
        "color_data": color_data,
    }


def ctx_field_styles(fields: tuple[str, ...], field_ids: list[dict] | None) -> list[dict]:
    """One ``style`` per ``{"type": "dv-ctx-field"}`` wrapper: shown when its field is in ``fields`` (pure)."""
    return [{} if (fid or {}).get("field") in fields else {"display": "none"} for fid in field_ids or []]


def components(vctx: ViewerContext) -> list:
    """The floating right-click menu (positioned and toggled clientside)."""
    import dash_mantine_components as dmc
    from dash import html

    all_cols = vctx.all_cols
    numeric_cols = vctx.numeric_cols
    categorical_cols = vctx.categorical_cols

    # Floating right-click config + metadata panel (F5/F67/F68). A point-accurate
    # native DMC Menu anchored to an arbitrary cursor position is impractical (DMC
    # Menu anchors to a target element, not a cursor x/y), so we use a position:fixed
    # Paper that a clientside contextmenu handler positions at the cursor and toggles.
    # The GUARANTEED baseline is still the figure's rich hovertemplate
    # (track/timepoint/class/value); this menu adds the hovered point's metadata AND
    # per-panel CONFIG controls (chart type, X, Y, Color-by, axis binning) that edit
    # the panel under the cursor (tracked in dv-ctx-panel) and auto-replot.
    _ctx_bin_mode_data = [
        {"label": "None", "value": "none"},
        {"label": "Percentile", "value": "percentile"},
        {"label": "Absolute", "value": "absolute"},
    ]

    def _ctx_bin_row(axis: str):
        """A 'Bin <axis> by' mode SegmentedControl + bins/width NumberInput (F68)."""
        return dmc.Stack(
            [
                dmc.Text(f"Bin {axis.upper()} by", size="xs", c="dimmed", fw=600),
                dmc.SegmentedControl(
                    id=f"dv-ctx-{axis}bin-mode",
                    data=_ctx_bin_mode_data,
                    value="none",
                    size="xs",
                    fullWidth=True,
                ),
                dmc.NumberInput(
                    id=f"dv-ctx-{axis}bin-val",
                    placeholder="bins / width",
                    size="xs",
                    min=0,
                    step=1,
                ),
            ],
            gap=2,
        )

    def _ctx_field(name: str, *children):
        """Wrap one menu field so the menu shows only the fields the panel type uses."""
        return html.Div(dmc.Stack(list(children), gap="xs"), id={"type": "dv-ctx-field", "field": name})

    context_menu = dmc.Paper(
        id="dv-context-menu",
        children=[
            # F5: the hovered point's metadata (populated by _render_context_menu).
            html.Div(id="dv-context-meta"),
            dmc.Divider(my="xs"),
            # F67: per-panel config — these edit the panel under the cursor.
            dmc.Stack(
                [
                    dmc.Text("Panel config", size="xs", fw=700),
                    # The menu Paper below is position:fixed zIndex:5000. Mantine
                    # comboboxes portal their option list to <body> at the default
                    # popover z-index (300), so without an override the dropdown
                    # paints BEHIND the menu and option clicks hit the menu instead
                    # of the option (the dropdown never applies). comboboxProps
                    # zIndex must exceed the Paper's 5000 so options are clickable.
                    _ctx_field(
                        "type",
                        dmc.Select(
                            id="dv-ctx-type",
                            label="Chart type",
                            data=_dropdown_options(list(CHART_TYPES)),
                            size="xs",
                            clearable=False,
                            comboboxProps={"zIndex": 6000},
                        ),
                    ),
                    # A categorical-X panel (bar/box/violin/stacked_area) gets only
                    # group columns here; _populate_ctx_config swaps the options.
                    _ctx_field(
                        "x",
                        dmc.Select(
                            id="dv-ctx-x",
                            label="X",
                            data=_dropdown_options(all_cols),
                            size="xs",
                            searchable=True,
                            comboboxProps={"zIndex": 6000},
                        ),
                    ),
                    # value=[] is load-bearing: DMC's MultiSelect defaults a missing
                    # value to a NEW [] every render and resyncs its state to it in an
                    # effect, a setState loop that ran until a timer won the race and
                    # set off React's "Maximum update depth exceeded" on page load.
                    _ctx_field(
                        "y",
                        dmc.MultiSelect(
                            id="dv-ctx-y",
                            label="Y",
                            value=[],
                            data=_dropdown_options(numeric_cols),
                            size="xs",
                            searchable=True,
                            comboboxProps={"zIndex": 6000},
                        ),
                    ),
                    # "(none)" is an explicit choice (it applies even while the rail
                    # colours by a class), so the Select is not clearable.
                    _ctx_field(
                        "color",
                        dmc.Select(
                            id="dv-ctx-color",
                            label="Color by",
                            data=_dropdown_options(["track_id", *categorical_cols], include_none=True),
                            size="xs",
                            clearable=False,
                            comboboxProps={"zIndex": 6000},
                        ),
                    ),
                    _ctx_field("xbin", _ctx_bin_row("x")),
                    _ctx_field("ybin", _ctx_bin_row("y")),
                    # 3D-only: the grey unselected-centroid overlay (mirrors the rail
                    # control) so it can be toggled from the scatter3d plot's own menu.
                    _ctx_field(
                        "unselected",
                        dmc.Text("Unselected centroids (3D)", size="xs", c="dimmed", fw=600),
                        dmc.Checkbox(
                            id="dv-ctx-show-unselected",
                            checked=False,
                            label="Grey context dots",
                            size="xs",
                        ),
                        dmc.Slider(
                            id="dv-ctx-unselected-opacity",
                            min=0.05,
                            max=1.0,
                            step=0.05,
                            value=0.3,
                            marks=[{"value": 0.3, "label": "0.3"}, {"value": 1.0, "label": "1"}],
                        ),
                    ),
                    # A lineage panel's menu offers only the lineage view mode (it
                    # mirrors dv-lineage-view, which every lineage panel follows).
                    _ctx_field(
                        "lineage_view",
                        dmc.Text("Lineage view", size="xs", c="dimmed", fw=600),
                        dmc.SegmentedControl(
                            id="dv-ctx-lineage-view",
                            data=list(LINEAGE_VIEW_OPTIONS),
                            value=LINEAGE_VIEW_PARENT_DAUGHTERS,
                            size="xs",
                            fullWidth=True,
                        ),
                    ),
                    # Clears this panel's X/Y/Color (and the primary chart's type)
                    # overrides so it follows the rail controls again.
                    _ctx_field(
                        "follow",
                        dmc.Button(
                            "Follow rail",
                            id="dv-ctx-follow-rail",
                            size="xs",
                            variant="light",
                            fullWidth=True,
                        ),
                    ),
                    # Why an edit was refused or adjusted (e.g. a box coloured by a
                    # column that holds no values here).
                    dmc.Text(id="dv-ctx-note", children="", size="xs", c="orange"),
                ],
                gap="xs",
                className="dv-no-drag",
            ),
        ],
        withBorder=True,
        shadow="md",
        p="sm",
        radius="sm",
        style={
            "position": "fixed",
            "display": "none",
            "zIndex": 5000,
            "minWidth": 220,
            "maxWidth": 280,
            "maxHeight": "70vh",
            "overflowY": "auto",
            # F67: the config controls are interactive, so the menu accepts pointer
            # events (the old metadata-only menu used pointerEvents:none).
            "pointerEvents": "auto",
        },
    )
    return [context_menu]


def register(app, vctx: ViewerContext) -> None:
    """Register the menu's metadata, open/position and per-panel config callbacks."""
    import dash_mantine_components as dmc
    from dash import ALL, Input, Output, State, callback, clientside_callback, ctx, no_update

    all_cols = vctx.all_cols
    categorical_cols = vctx.categorical_cols
    _axis_ctx = vctx.axis_context_fn

    # APPROACH (documented per the task): the figure builder's rich hovertemplate is
    # the GUARANTEED baseline — hovering any point shows track/timepoint/class/value.
    # ON TOP of that, right-click shows the LAST hovered point's metadata in a small
    # floating panel: a point-accurate native contextmenu->nearest-point hit-test is
    # impractical clientside, so we track the last hoverData in dv-last-hover (the
    # server callback below) and a clientside contextmenu handler on the chart
    # preventDefaults the browser menu and shows our panel (positioned at the cursor)
    # populated from that last point's customdata. Right-click anywhere over the chart
    # reads the most-recently-hovered point.
    @callback(
        Output("dv-last-hover", "data"),
        Input("dv-chart", "hoverData"),
        prevent_initial_call=True,
    )
    def _track_last_hover(hover):
        # Stash the hovered point's customdata row (track_id, timepoint, class, value)
        # so a subsequent right-click can render it in the metadata panel.
        points = (hover or {}).get("points") or []
        if not points or not isinstance(points[0], dict):
            return no_update
        return points[0].get("customdata")

    @callback(
        Output("dv-context-meta", "children"),
        Input("dv-last-hover", "data"),
    )
    def _render_context_menu(customdata):
        pairs = metadata_pairs(customdata)
        if not pairs:
            return [dmc.Text("Hover a point, then right-click", size="xs", c="dimmed")]
        rows = [
            dmc.Group(
                [
                    dmc.Text(f"{label}:", size="xs", c="dimmed", fw=600),
                    dmc.Text(value, size="xs"),
                ],
                gap="xs",
                justify="space-between",
                wrap="nowrap",
            )
            for label, value in pairs
        ]
        return [dmc.Stack(rows, gap=2)]

    # F5/F67: turn a right-click on ANY panel into the floating config + metadata
    # panel at the cursor (preventing the browser's default menu); a left-click
    # OUTSIDE the menu hides it.
    #
    # The PRIOR handler bound a contextmenu listener to the OUTER #dv-chart div,
    # which Dash re-renders (replacing the inner Plotly node) on every figure update
    # — the listener went stale. F67 also needs the menu to open on EVERY panel and
    # to know WHICH panel was clicked. So this version uses ONE document-level
    # DELEGATED contextmenu listener (bound once, never stale): on right-click it
    #   * walks up from the event target to the closest panel's dcc.Graph node
    #     (the primary #dv-chart, or a {"type":"dv-panel-graph","panel":id} node),
    #   * resolves that panel id (PRIMARY_CHART_PANEL_ID for the primary chart),
    #   * publishes it into dv-ctx-panel via set_props (the config callbacks edit
    #     THAT panel), and positions + shows the menu at the cursor.
    # A left-click closes the menu UNLESS it lands inside the menu (so the config
    # controls stay interactive).
    clientside_callback(
        """
        function(_fig, _children) {
            const menu = document.getElementById('dv-context-menu');
            if (!menu) { return window.dash_clientside.no_update; }
            const PRIMARY = '__PRIMARY_CHART_PANEL_ID__';
            const PRIMARY_LINEAGE = '__PRIMARY_LINEAGE_PANEL_ID__';
            function panelIdFromNode(node) {
                // Primary chart graph node.
                if (node.closest('#dv-chart')) { return PRIMARY; }
                // Primary lineage graph: its menu offers the lineage view mode.
                if (node.closest('#dv-lineage')) { return PRIMARY_LINEAGE; }
                // Extra panel graph: dcc.Graph id is the stringified pattern dict.
                let el = node;
                while (el && el !== document.body) {
                    const id = el.id;
                    if (id && id.charAt(0) === '{') {
                        try {
                            const parsed = JSON.parse(id);
                            if (parsed && parsed.type === 'dv-panel-graph') {
                                return String(parsed.panel);
                            }
                        } catch (e) { /* not a pattern id */ }
                    }
                    el = el.parentElement;
                }
                return null;
            }
            if (!window.__bfsCtxMenuBound) {
                window.__bfsCtxMenuBound = true;
                // Close on a left-click OUTSIDE the menu (clicks inside drive the
                // config controls and must not dismiss it). Mantine Select/MultiSelect
                // render their option list in a body PORTAL (outside #dv-context-menu),
                // so a click on an option is "outside" the menu — keep the menu open
                // for those so picking an X/Y/Color value actually applies instead of
                // dismissing the menu before the Select's onChange fires.
                const DROPDOWN_SEL =
                    '[data-combobox-dropdown],.mantine-Combobox-dropdown,.mantine-Popover-dropdown,' +
                    '[role="listbox"],[role="option"],[data-combobox-option]';
                document.addEventListener('click', function(ev) {
                    if (menu.contains(ev.target)) { return; }
                    if (ev.target.closest && ev.target.closest(DROPDOWN_SEL)) { return; }
                    menu.style.display = 'none';
                });
                // NOTE: the double-click->napari trigger is intentionally NOT a DOM
                // 'dblclick' listener. Plotly consumes the double-click on the plot
                // area (its built-in axis autoscale/reset), so a document-level
                // 'dblclick' never fires for clicks on a point. The double-click is
                // detected instead from two clickData events on the SAME point in
                // quick succession — the signal Plotly DOES emit — in the
                // _dv_dblclick_from_clickdata clientside callback below.
                document.addEventListener('contextmenu', function(ev) {
                    const panel = panelIdFromNode(ev.target);
                    if (!panel) { return; }  // right-click off any panel: native menu.
                    ev.preventDefault();
                    window.dash_clientside.set_props('dv-ctx-panel', {data: panel});
                    const pad = 8;
                    menu.style.display = 'block';
                    const w = menu.offsetWidth || 220;
                    const h = menu.offsetHeight || 200;
                    let x = ev.clientX + pad;
                    let y = ev.clientY + pad;
                    if (x + w > window.innerWidth) { x = Math.max(pad, ev.clientX - w - pad); }
                    if (y + h > window.innerHeight) { y = Math.max(pad, ev.clientY - h - pad); }
                    menu.style.left = x + 'px';
                    menu.style.top = y + 'px';
                });
            }
            return window.dash_clientside.no_update;
        }
        """.replace("__PRIMARY_CHART_PANEL_ID__", PRIMARY_CHART_PANEL_ID).replace(
            "__PRIMARY_LINEAGE_PANEL_ID__", PRIMARY_LINEAGE_PANEL_ID
        ),
        Output("dv-context-menu", "id"),
        Input("dv-chart", "figure"),
        Input("dv-context-menu", "children"),
    )

    def _ctx_rail(gx, gy, gcolor, gtype) -> dict:
        """The rail values an unset panel field follows."""
        return {"type": gtype, "x": gx, "y": gy, "color_by": gcolor}

    def _filter_scene(filter_data) -> str | None:
        """The scene the views show (dv-filter-state; None = All scenes, or not collected yet)."""
        state = vctx.filter_state(filter_data)
        return state.scene if state is not None else None

    # F67/P0-02: when the right-click target panel changes (set by the clientside
    # handler above), POPULATE the menu from that panel's EFFECTIVE config: its own
    # override per field, else the live rail value, with the colour shown as rendered.
    # Only the fields the panel's type uses are shown, and a categorical-X type lists
    # only group columns. "Follow rail" lands here too: it clears the target panel's
    # overrides and then repopulates the menu from the result.
    @callback(
        Output("dv-ctx-type", "value"),
        Output("dv-ctx-x", "value"),
        Output("dv-ctx-x", "data"),
        Output("dv-ctx-y", "value"),
        Output("dv-ctx-color", "value"),
        Output("dv-ctx-color", "data"),
        Output("dv-ctx-xbin-mode", "value"),
        Output("dv-ctx-xbin-val", "value"),
        Output("dv-ctx-ybin-mode", "value"),
        Output("dv-ctx-ybin-val", "value"),
        Output({"type": "dv-ctx-field", "field": ALL}, "style"),
        Output("dv-ctx-note", "children"),
        Output("dv-panels", "data", allow_duplicate=True),
        Input("dv-ctx-panel", "data"),
        Input("dv-ctx-follow-rail", "n_clicks"),
        State("dv-panels", "data"),
        State("dv-x", "value"),
        State("dv-y", "value"),
        State("dv-color", "value"),
        State("dv-chart-type", "value"),
        # C5: the resolved scene (None = All scenes), not the raw picker value.
        State("dv-filter-state", "data"),
        State({"type": "dv-ctx-field", "field": ALL}, "id"),
        prevent_initial_call=True,
    )
    def _populate_ctx_config(panel_id, _follow, panels, gx, gy, gcolor, gtype, filter_data, field_ids):
        skip = [no_update] * len(field_ids or [])
        target = _target_panel(panels, panel_id)
        if target is None:
            return (*(no_update,) * 10, skip, no_update, no_update)
        rail = _ctx_rail(gx, gy, gcolor, gtype)
        actx = _axis_ctx(_filter_scene(filter_data))
        new_panels = no_update
        if ctx.triggered_id == "dv-ctx-follow-rail":
            reset = follow_rail_panels(panels, panel_id, rail, actx)
            if reset is not None:
                new_panels = reset
                target = _target_panel(reset, panel_id)
        view = ctx_menu_view(target, rail, actx, all_cols, categorical_cols)
        styles = ctx_field_styles(view["fields"], field_ids)
        if view["type"] not in CHART_TYPES:
            # A lineage panel: only its view mode (seeded by _seed_ctx_lineage_view).
            return (*(no_update,) * 10, styles, "", new_panels)
        return (
            view["type"],
            view["x"],
            view["x_data"],
            view["y"],
            view["color_by"],
            view["color_data"],
            view["x_bin"]["mode"],
            view["x_bin"].get("value"),
            view["y_bin"]["mode"],
            view["y_bin"].get("value"),
            styles,
            "",
            new_panels,
        )

    # The lineage panels' menu mirrors dv-lineage-view (every lineage panel follows
    # it): seed it when the menu opens, write it back only on a real change.
    @callback(
        Output("dv-ctx-lineage-view", "value"),
        Input("dv-ctx-panel", "data"),
        State("dv-lineage-view", "value"),
        prevent_initial_call=True,
    )
    def _seed_ctx_lineage_view(panel_id, view):
        if not panel_id:
            return no_update
        return view or LINEAGE_VIEW_PARENT_DAUGHTERS

    @callback(
        Output("dv-lineage-view", "value", allow_duplicate=True),
        Input("dv-ctx-lineage-view", "value"),
        State("dv-lineage-view", "value"),
        prevent_initial_call=True,
    )
    def _apply_ctx_lineage_view(view, current):
        return view if view and view != current else no_update

    # The right-click menu's "Unselected centroids (3D)" controls mirror the rail
    # controls (dv-3d-show-unselected / dv-3d-unselected-opacity), which is what
    # _update_chart reads for the scatter3d grey overlay. Seed the menu controls
    # from the rail when the menu opens (a panel change), and write the rail when
    # the menu controls change — so the scatter3d overlay can be toggled from the
    # plot's own menu. (Seeding only on menu-open avoids a sync feedback loop.)
    @callback(
        Output("dv-ctx-show-unselected", "checked"),
        Output("dv-ctx-unselected-opacity", "value"),
        Input("dv-ctx-panel", "data"),
        State("dv-3d-show-unselected", "checked"),
        State("dv-3d-unselected-opacity", "value"),
        prevent_initial_call=True,
    )
    def _seed_ctx_unselected(panel_id, show, opacity):
        if not panel_id:
            return no_update, no_update
        return bool(show), (opacity if opacity is not None else 0.3)

    @callback(
        Output("dv-3d-show-unselected", "checked", allow_duplicate=True),
        Output("dv-3d-unselected-opacity", "value", allow_duplicate=True),
        Input("dv-ctx-show-unselected", "checked"),
        Input("dv-ctx-unselected-opacity", "value"),
        State("dv-3d-show-unselected", "checked"),
        State("dv-3d-unselected-opacity", "value"),
        prevent_initial_call=True,
    )
    def _apply_ctx_unselected(show, opacity, rail_show, rail_opacity):
        show = bool(show)
        opacity = opacity if opacity is not None else 0.3
        # The menu is seeded from the rail when it opens. Writing that echo back
        # re-rendered the chart and every extra panel on each right-click.
        return (
            show if show != bool(rail_show) else no_update,
            opacity if opacity != rail_opacity else no_update,
        )

    # F67/F68/P0-02: a change to a config control folds THAT ONE field into the
    # TARGET panel's dv-panels entry only (apply_ctx_edit); every other panel, and the
    # target's unedited fields, keep following the rail. _populate_ctx_config seeds
    # these controls with the panel's effective values when the menu opens, which
    # re-fires this callback; apply_ctx_edit treats a value equal to what the panel
    # renders as a no-op, so those seed-echoes pin nothing. The X/Y bin mode+value
    # pair is one bin spec. A type change refreshes the menu (fields, X options and
    # the re-picked X); a refused colour is put back and explained in dv-ctx-note.
    @callback(
        Output("dv-panels", "data", allow_duplicate=True),
        Output("dv-ctx-x", "value", allow_duplicate=True),
        Output("dv-ctx-x", "data", allow_duplicate=True),
        Output("dv-ctx-color", "value", allow_duplicate=True),
        Output("dv-ctx-color", "data", allow_duplicate=True),
        Output({"type": "dv-ctx-field", "field": ALL}, "style", allow_duplicate=True),
        Output("dv-ctx-note", "children", allow_duplicate=True),
        Input("dv-ctx-type", "value"),
        Input("dv-ctx-x", "value"),
        Input("dv-ctx-y", "value"),
        Input("dv-ctx-color", "value"),
        Input("dv-ctx-xbin-mode", "value"),
        Input("dv-ctx-xbin-val", "value"),
        Input("dv-ctx-ybin-mode", "value"),
        Input("dv-ctx-ybin-val", "value"),
        State("dv-ctx-panel", "data"),
        State("dv-panels", "data"),
        State("dv-x", "value"),
        State("dv-y", "value"),
        State("dv-color", "value"),
        State("dv-chart-type", "value"),
        # C5: the resolved scene (None = All scenes), not the raw picker value.
        State("dv-filter-state", "data"),
        State({"type": "dv-ctx-field", "field": ALL}, "id"),
        prevent_initial_call=True,
    )
    def _apply_ctx_config(
        ctype,
        cx,
        cy,
        ccolor,
        xmode,
        xval,
        ymode,
        yval,
        panel_id,
        panels,
        gx,
        gy,
        gcolor,
        gtype,
        filter_data=None,
        field_ids=None,
    ):
        skip_styles = [no_update] * len(field_ids or [])
        unchanged = (no_update, no_update, no_update, no_update, no_update, skip_styles, no_update)
        if not panel_id:
            return unchanged
        trig = ctx.triggered_id
        # Build a SINGLE-field edit for the control that fired (the X/Y bin mode and
        # value controls share one axis spec). A foreign trigger is ignored.
        if trig == "dv-ctx-type":
            edit = {"type": ctype}
        elif trig == "dv-ctx-x":
            edit = {"x": cx}
        elif trig == "dv-ctx-y":
            edit = {"y": cy}
        elif trig == "dv-ctx-color":
            edit = {"color_by": ccolor}
        elif trig in ("dv-ctx-xbin-mode", "dv-ctx-xbin-val"):
            edit = {"x_bin": {"mode": xmode, "value": xval}}
        elif trig in ("dv-ctx-ybin-mode", "dv-ctx-ybin-val"):
            edit = {"y_bin": {"mode": ymode, "value": yval}}
        else:
            return unchanged
        rail = _ctx_rail(gx, gy, gcolor, gtype)
        actx = _axis_ctx(_filter_scene(filter_data))
        merged, note = apply_ctx_edit(panels, panel_id, edit, rail, actx)
        if merged is None and note is None:
            return unchanged
        view = ctx_menu_view(_target_panel(merged or panels, panel_id), rail, actx, all_cols, categorical_cols)
        type_changed = trig == "dv-ctx-type" and merged is not None
        return (
            merged if merged is not None else no_update,
            view["x"] if type_changed else no_update,
            view["x_data"] if type_changed else no_update,
            view["color_by"] if type_changed or note else no_update,
            view["color_data"] if type_changed else no_update,
            ctx_field_styles(view["fields"], field_ids) if type_changed else skip_styles,
            note or "",
        )

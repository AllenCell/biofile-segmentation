"""The header bar: title and view-mode subtitle, the view-mode Select, the Views menu,
the Ask Claude button, the live badge and the light/dark toggle.

The view mode (tracking / timelapse / plate / single, see :mod:`bfs2.ui.dashboard.modes`)
the viewer opened in is in ``vctx.view_mode``; a choice in the ``dv-mode`` Select is
persisted for the project and published in the ``dv-mode-resolved`` store, which every
mode-aware callback reads. The Views menu is one Popover holding every preset control,
so nothing in the 64 px header overflows at any width.
"""

from __future__ import annotations

from bfs2.analytics.presets import exports_dir, load_presets, presets_store_path
from bfs2.ui.dashboard import batch_qc_panel
from bfs2.ui.dashboard.assistant_bridge import ask_button
from bfs2.ui.dashboard.context import _WRAP_STYLE, ViewerContext, _dropdown_options
from bfs2.ui.dashboard.export_data_callbacks import export_menu_section
from bfs2.ui.dashboard.mode_state import choose_viewer_mode, mode_from_store, mode_select_value, mode_store_data
from bfs2.ui.dashboard.modes import MODE_SPECS, mode_options, subtitle_text
from bfs2.ui.dashboard.view_config import visible_preset_names

__all__ = [
    "components",
    "register",
]

_ELLIPSIS = {"whiteSpace": "nowrap", "overflow": "hidden", "textOverflow": "ellipsis"}


def _views_menu(presets_root: str, export_section):
    """The "Views" Popover: named presets, the per-mode default, export and import, then ``export_section``.

    F12/F24/F69: Save / Load are NAMED presets kept in the project
    (:func:`~bfs2.analytics.presets.presets_store_path`); Export / Import are single
    shareable .json files under :func:`~bfs2.analytics.presets.exports_dir`. Each
    captures the full view (per-panel config, layout and filters). The dropdown stays
    mounted (``keepMounted``) so every id the preset callbacks bind is always in the
    layout, and the preset Select's options render inside it, so picking one does not
    count as a click outside that closes the menu.
    """
    import dash_mantine_components as dmc
    from dash import dcc
    from dash_iconify import DashIconify

    presets_file = str(presets_store_path(presets_root or "."))
    exports_folder = str(exports_dir(presets_root or "."))
    preset_names = visible_preset_names(load_presets(presets_root))

    body = dmc.Stack(
        [
            dmc.Text("Saved views", size="xs", fw=600, c="dimmed", tt="uppercase"),
            dmc.Select(
                id="dv-preset-select",
                data=_dropdown_options(preset_names),
                value=None,
                placeholder="Pick a saved view",
                searchable=True,
                clearable=True,
                # Re-picking the selected view keeps it (Save selects what it saved).
                allowDeselect=False,
                size="xs",
                comboboxProps={"withinPortal": False},
            ),
            dmc.Group(
                [
                    dmc.Tooltip(
                        dmc.Button("Load preset", id="dv-preset-load", size="xs", variant="light"),
                        label="Restore the picked view (panels + axes/color/binning + filters)",
                        withArrow=True,
                    ),
                    dmc.Button("Delete", id="dv-preset-delete", size="xs", variant="light", color="red"),
                    dmc.Tooltip(
                        dmc.Button(
                            "Export to file",
                            id="dv-preset-export",
                            size="xs",
                            variant="subtle",
                            leftSection=DashIconify(icon="tabler:download", width=12),
                        ),
                        label=f"Shareable .json → {exports_folder}",
                        withArrow=True,
                        multiline=True,
                        w=300,
                    ),
                ],
                gap="xs",
            ),
            dmc.Divider(),
            dmc.Group(
                [
                    dmc.TextInput(
                        id="dv-preset-name", placeholder="Name for the current view", size="xs", style={"flex": 1}
                    ),
                    dmc.Tooltip(
                        dmc.Button("Save preset", id="dv-preset-save", size="xs", variant="light"),
                        label=f"Named, in-project preset → {presets_file}",
                        withArrow=True,
                        multiline=True,
                        w=300,
                    ),
                ],
                gap="xs",
                wrap="nowrap",
            ),
            # F30: the CURRENT view becomes this view mode's default, opened on the
            # next launch in that mode.
            dmc.Button(
                "Set as default for this mode",
                id="dv-set-default",
                size="xs",
                variant="light",
                color="teal",
                leftSection=DashIconify(icon="tabler:star", width=12),
            ),
            dcc.Upload(
                id="dv-preset-import",
                children=dmc.Button(
                    "Import from file",
                    size="xs",
                    variant="subtle",
                    leftSection=DashIconify(icon="tabler:upload", width=12),
                ),
            ),
            # F69: where each kind of file is written (figures, tables and snapshots
            # go to visualizations/exports, listed under Export data below).
            dmc.Text(
                f"Presets saved in {presets_file} · View files (.json) written to {exports_folder}",
                id="dv-preset-paths",
                size="xs",
                c="dimmed",
                style=_WRAP_STYLE,
            ),
            dmc.Divider(),
            export_section,
        ],
        gap="xs",
    )
    return dmc.Popover(
        [
            dmc.PopoverTarget(
                dmc.Button(
                    "Views & export",
                    id="dv-views-button",
                    size="xs",
                    variant="light",
                    leftSection=DashIconify(icon="tabler:bookmarks", width=14),
                    rightSection=DashIconify(icon="tabler:chevron-down", width=14),
                )
            ),
            dmc.PopoverDropdown(body, style={"maxHeight": "calc(100vh - 80px)", "overflowY": "auto"}),
        ],
        id="dv-views-menu",
        position="bottom-end",
        width=360,
        shadow="md",
        withArrow=True,
        keepMounted=True,
        trapFocus=False,
    )


def components(vctx: ViewerContext) -> list:
    """The AppShell header, holding the ``dv-mode-resolved`` store."""
    import dash_mantine_components as dmc
    from dash import dcc
    from dash_iconify import DashIconify

    mode_data = mode_store_data(vctx.view_mode, vctx.traits)

    # The view mode: "Auto (<detected> · <dims>)" first, then each mode, those the
    # data cannot fill disabled with the reason.
    mode_select = dmc.Select(
        id="dv-mode",
        data=mode_options(vctx.traits),
        value=mode_select_value(vctx.view_mode),
        allowDeselect=False,
        clearable=False,
        size="xs",
        w=240,
        leftSection=DashIconify(icon="tabler:layout-dashboard", width=14),
    )

    theme_toggle = dmc.Switch(
        id="dv-color-scheme-toggle",
        checked=True,
        onLabel=DashIconify(icon="radix-icons:moon", width=14),
        offLabel=DashIconify(icon="radix-icons:sun", width=14),
        size="md",
        color="indigo",
        persistence=True,
    )

    header = dmc.AppShellHeader(
        [
            dmc.Group(
                [
                    dmc.Group(
                        [
                            dmc.Burger(id="dv-burger", size="sm", opened=True),
                            DashIconify(icon="tabler:chart-histogram", width=26, color="var(--mantine-color-indigo-4)"),
                            dmc.Stack(
                                [
                                    dmc.Title("BFS Data Viewer", order=4, m=0),
                                    dmc.Text(
                                        mode_data["subtitle"],
                                        id="dv-mode-subtitle",
                                        size="xs",
                                        c="dimmed",
                                        style=_ELLIPSIS,
                                    ),
                                ],
                                gap=0,
                                style={"minWidth": 0},
                            ),
                        ],
                        gap="sm",
                        wrap="nowrap",
                        style={"minWidth": 0},
                    ),
                    dmc.Group(
                        [
                            mode_select,
                            _views_menu(vctx.presets_root, export_menu_section(vctx)),
                            batch_qc_panel.header_button(),
                            # "Ask Claude about this view" (the assistant bridge owns it).
                            ask_button(vctx),
                            dmc.Badge("● live", id="dv-status", color="teal", variant="light"),
                            theme_toggle,
                        ],
                        gap="sm",
                        wrap="nowrap",
                    ),
                ],
                justify="space-between",
                h="100%",
                px="md",
                wrap="nowrap",
            ),
            # The view mode every mode-aware callback reads (mode_state.mode_store_data).
            dcc.Store(id="dv-mode-resolved", data=mode_data),
        ]
    )
    return [header]


def register(app, vctx: ViewerContext) -> None:
    """Register the burger and light/dark clientside callbacks and the view-mode switch."""
    from dash import Input, Output, State, callback, clientside_callback, ctx, no_update

    store = vctx.store
    launch_mode = vctx.view_mode.mode

    # DMC Burger is a controlled component: clicking only bumps n_clicks, it never
    # flips its own `opened`. This clientside callback toggles dv-burger.opened on
    # each click so the burger actually collapses/expands the rail (the n_clicks
    # parity gives the open/closed state without needing the prior `opened` value).
    clientside_callback(
        "(n) => (n || 0) % 2 === 0",
        Output("dv-burger", "opened"),
        Input("dv-burger", "n_clicks"),
    )

    clientside_callback(
        """
        (switchOn) => {
           document.documentElement.setAttribute(
               'data-mantine-color-scheme', switchOn ? 'dark' : 'light');
           return window.dash_clientside.no_update
        }
        """,
        Output("dv-color-scheme-toggle", "id"),
        Input("dv-color-scheme-toggle", "checked"),
    )

    # A choice in the mode Select is saved for the project (Auto deletes the saved
    # choice) and, when it changes the mode, published in dv-mode-resolved: the
    # chart-type and Add-panel menus, the axis rules and the default view follow it.
    # A store rebuild (dv-store-rev: a classifier change swaps the store) re-reads
    # the traits for the Select's options and the subtitle, and keeps the mode: a
    # new dv-mode-resolved would re-apply the mode's default view.
    @callback(
        Output("dv-mode-resolved", "data"),
        Output("dv-mode-subtitle", "children"),
        Output("dv-mode", "data"),
        Input("dv-mode", "value"),
        Input("dv-store-rev", "data"),
        State("dv-mode-resolved", "data"),
        prevent_initial_call=True,
    )
    def _on_mode_select(choice, _store_rev, current):
        traits = store.dataset_traits()
        if ctx.triggered_id == "dv-store-rev":
            spec = MODE_SPECS[mode_from_store(current, launch_mode)]
            return no_update, subtitle_text(spec, traits), mode_options(traits)
        data = mode_store_data(choose_viewer_mode(choice, vctx.presets_root, traits), traits)
        if data["mode"] == mode_from_store(current, launch_mode):
            return no_update, data["subtitle"], no_update
        return data, data["subtitle"], no_update

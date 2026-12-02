"""The keyed widgets each page draws with plain ``st.*`` calls, read from the pages' own source.

Settings widgets (``sm.<widget>``) save a registered setting, which Claude changes with
``bfs_propose_params``. Everything else a page draws with a key -- which file-list row Load Data
inspects, the preview's scene and timepoint, channel and layout pickers -- is screen state Claude
can only reach by setting the widget, and this is the list it picks from. Like ``setting_tabs``
it walks the source with ``ast``, so it follows the pages as they change; a key built from an
f-string (``f"tiff_layout_select_{dir_key}"``) becomes a ``re:`` pattern, matched against the keys
the page actually drew.

Nothing here imports the pages.
"""

from __future__ import annotations

import ast
import functools
import re
from dataclasses import dataclass

from .setting_tabs import _APP_DIR, TABBED_PAGES, _key_pattern, _module

#: Page module -> the app's page id, for every page that draws widgets.
PAGE_MODULES: dict[str, str] = {
    **TABBED_PAGES,
    "load_data": "load_data",
    "plugins": "plugins",
    "postprocessing": "postprocessing",
}
#: The ``st`` widget calls whose value a key holds, and the kind each is reported as.
VALUE_WIDGETS = frozenset(
    {
        "checkbox",
        "toggle",
        "number_input",
        "text_input",
        "text_area",
        "selectbox",
        "multiselect",
        "radio",
        "slider",
        "select_slider",
        "segmented_control",
        "pills",
        "color_picker",
    }
)
#: Keyed buttons are listed too (kind ``button``), so Claude learns the real key of one whose key
#: names its channel, file or folder; it presses them with ``bfs_press_button``.
_BUTTONS = frozenset({"button", "form_submit_button"})


@dataclass(frozen=True)
class WidgetInfo:
    """A keyed widget a page draws: its kind (the ``st`` call), key (or ``re:`` pattern) and label."""

    page: str
    kind: str
    key: str
    label: str | None

    def matches(self, key: str) -> bool:
        return re.match(self.key[3:], key) is not None if self.key.startswith("re:") else key == self.key


def _local_strings(func: ast.FunctionDef) -> dict[str, ast.expr]:
    """Names a function binds to a string or f-string (``widget_key = f"..."``), first binding wins."""
    out: dict[str, ast.expr] = {}
    for node in ast.walk(func):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant | ast.JoinedStr):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    out.setdefault(target.id, node.value)
    return out


def _key_of(node: ast.expr, local: dict[str, ast.expr], constants: dict[str, ast.expr]) -> str | None:
    if isinstance(node, ast.Name):
        node = local.get(node.id) or constants.get(node.id) or node
    return _key_pattern(node)


def _is_settings_widget(call: ast.Call) -> bool:
    return isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id == "sm"


@functools.cache
def page_widgets() -> tuple[WidgetInfo, ...]:
    """Every keyed ``st`` value widget and button on every page, sorted by page and key (one per key)."""
    found: dict[tuple[str, str], WidgetInfo] = {}
    for stem, page in PAGE_MODULES.items():
        module = _module(_APP_DIR / "pages" / f"{stem}.py")
        if module is None:
            continue
        for func in (n for n in ast.walk(module.tree) if isinstance(n, ast.FunctionDef)):
            local = _local_strings(func)
            for call in (n for n in ast.walk(func) if isinstance(n, ast.Call)):
                if not (isinstance(call.func, ast.Attribute) and call.func.attr in VALUE_WIDGETS | _BUTTONS):
                    continue
                if _is_settings_widget(call):
                    continue
                key_node = next((k.value for k in call.keywords if k.arg == "key"), None)
                key = _key_of(key_node, local, module.constants) if key_node is not None else None
                if key is None:
                    continue
                label = module.literal(call.args[0]) if call.args else None
                kind = "button" if call.func.attr in _BUTTONS else call.func.attr
                found.setdefault((page, key), WidgetInfo(page, kind, key, label if isinstance(label, str) else None))
    return tuple(sorted(found.values(), key=lambda w: (list(PAGE_MODULES.values()).index(w.page), w.key)))


def find_widget(page: str, key: str) -> WidgetInfo | None:
    """The widget ``key`` names on ``page``: an exact key wins over a pattern, and a more specific
    pattern (more literal text) over a looser one, as in ``setting_tabs.setting_tab``: scene_sel_all
    is the button ``re:^.*scene_sel_all$``, not the checkbox ``re:^.*scene_sel_.*$``."""
    candidates = [w for w in page_widgets() if w.page == page and w.matches(key)]
    exact = next((w for w in candidates if not w.key.startswith("re:")), None)
    return exact or max(candidates, key=lambda w: len(w.key.replace(".*", "")), default=None)


__all__ = ["PAGE_MODULES", "VALUE_WIDGETS", "WidgetInfo", "find_widget", "page_widgets"]

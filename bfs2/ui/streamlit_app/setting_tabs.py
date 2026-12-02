"""Which page tab shows each setting, read from the pages' own source.

A setting Claude changes is only visible if the user is looking at the tab that draws its
widget: a label-free setting changed while Preprocessing shows its Black Reference tab changes
out of sight. Each tabbed page renders its tabs as ``with tabs[i]: render_x(...)``, and the
widgets inside are ``sm.<widget>(label, "key", ...)`` calls (the CSV name is ``param_name`` when
given, else the key). This module walks that structure with ``ast`` -- following the calls a tab
block makes into functions of the same page or of other ``streamlit_app`` modules -- so the map
follows the pages as they change and cannot drift from them. A key built with an f-string
(``f"const_ch{c}_raw_max"``) becomes a pattern.

Nothing here imports the pages, so it is cheap to call from the assistant's tools.
"""

from __future__ import annotations

import ast
import functools
import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_APP_DIR = Path(__file__).resolve().parent
#: Page modules with ``st.tabs`` -> the app's page id.
TABBED_PAGES: dict[str, str] = {
    "pipeline": "pipeline",
    "preprocessing": "preprocessing",
    "segment": "segmentation",
    "features": "features",
    "classification": "classification",
    "track": "tracking",
    "visualize": "visualization",
}
#: ``sm`` widget methods whose second positional argument (or ``key=``) is the widget key.
_SM_WIDGETS = frozenset(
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
    }
)
#: How deep a tab block's calls are followed (render_tab -> section helper -> widget helper ...).
_MAX_DEPTH = 6


@dataclass(frozen=True)
class SettingTab:
    """Where a setting's widget is drawn: the page, its ``st.tabs`` key and the tab label."""

    page: str
    tabs_key: str
    label: str


class _Module:
    """One parsed module: its functions, its module-level string constants and what it imports."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.tree = ast.parse(path.read_text(encoding="utf-8"))
        self.functions: dict[str, ast.FunctionDef] = {}
        self.constants: dict[str, ast.expr] = {}
        self.imports: dict[str, tuple[Path, str]] = {}
        for node in self.tree.body:
            if isinstance(node, ast.FunctionDef):
                self.functions[node.name] = node
            elif isinstance(node, ast.Assign | ast.AnnAssign):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name) and node.value is not None:
                        self.constants[target.id] = node.value
            elif isinstance(node, ast.ImportFrom) and node.level:
                base = path.parent
                for _ in range(node.level - 1):
                    base = base.parent
                module = base.joinpath(*(node.module or "").split(".")) if node.module else base
                source = module.with_suffix(".py") if module.with_suffix(".py").is_file() else module / "__init__.py"
                for alias in node.names:
                    self.imports[alias.asname or alias.name] = (source, alias.name)

    def literal(self, node: ast.expr | None) -> object:
        """A literal value, following a module-level constant name once."""
        if isinstance(node, ast.Name) and node.id in self.constants:
            node = self.constants[node.id]
        if node is None:
            return None
        try:
            return ast.literal_eval(node)
        except ValueError:
            return None


@functools.cache
def _module(path: Path) -> _Module | None:
    try:
        return _Module(path)
    except (OSError, SyntaxError) as exc:
        logger.info("Could not read %s for the setting -> tab map: %s", path, exc)
        return None


def _key_pattern(node: ast.expr) -> str | None:
    """A widget key: a plain string, or an f-string as an anchored regex (``const_ch{c}_x`` -> ``const_ch.*_x``;
    a placeholder may be empty, as ``f"{key_prefix}scene_sel_all"`` with no prefix is)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = [
            re.escape(v.value) if isinstance(v, ast.Constant) and isinstance(v.value, str) else ".*"
            for v in node.values
        ]
        return "re:^" + "".join(parts) + "$"
    return None


def _loop_values(module: _Module, func: ast.AST) -> dict[str, list[str]]:
    """Names bound by ``for`` loops over a literal list (``for key, label in steps:``) -> their string values."""
    local = {
        t.id: n.value for n in ast.walk(func) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)
    }
    values: dict[str, list[str]] = {}
    for loop in (n for n in ast.walk(func) if isinstance(n, ast.For)):
        source = local.get(loop.iter.id, loop.iter) if isinstance(loop.iter, ast.Name) else loop.iter
        items = module.literal(source)
        if not isinstance(items, list | tuple):
            continue
        names = [loop.target] if isinstance(loop.target, ast.Name) else getattr(loop.target, "elts", [])
        for index, target in enumerate(names):
            if not isinstance(target, ast.Name):
                continue
            picked = [item if isinstance(loop.target, ast.Name) else item[index] for item in items]
            values.setdefault(target.id, []).extend(str(v) for v in picked if isinstance(v, str))
    return values


def _settings_of(node: ast.expr, loops: dict[str, list[str]]) -> list[str]:
    if isinstance(node, ast.Name):
        return list(loops.get(node.id, []))
    pattern = _key_pattern(node)
    return [pattern] if pattern is not None else []


def _widget_settings(call: ast.Call, loops: dict[str, list[str]]) -> list[str] | None:
    """The CSV settings an ``sm.<widget>(...)`` call binds (a loop's call binds each value), or None
    for any other call."""
    func = call.func
    if not (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "sm"):
        return None
    if func.attr not in _SM_WIDGETS:
        return None
    keywords = {k.arg: k.value for k in call.keywords if k.arg}
    if "param_name" in keywords:
        return _settings_of(keywords["param_name"], loops)
    if len(call.args) >= 2:
        return _settings_of(call.args[1], loops)
    if "key" in keywords:
        return _settings_of(keywords["key"], loops)
    return []


def _written_setting(call: ast.Call) -> str | None:
    """The setting a ``set_param("name", ...)`` call writes (a tab that saves a setting shows it), or None."""
    if isinstance(call.func, ast.Name) and call.func.id == "set_param" and call.args:
        first = call.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            return first.value
    return None


def _settings_in(
    module: _Module, node: ast.AST, depth: int, seen: set[tuple[Path, str]], loops: dict[str, list[str]]
) -> tuple[list[str], list[str]]:
    """Every setting whose widget ``node`` draws, and every setting it saves with ``set_param``,
    following calls into functions this module can see."""
    widgets: list[str] = []
    written: list[str] = []
    for call in (n for n in ast.walk(node) if isinstance(n, ast.Call)):
        settings = _widget_settings(call, loops)
        if settings is not None:
            widgets.extend(settings)
            continue
        if (name_written := _written_setting(call)) is not None:
            written.append(name_written)
            continue
        if depth >= _MAX_DEPTH or not isinstance(call.func, ast.Name):
            continue
        name = call.func.id
        target: tuple[_Module | None, str] = (None, name)
        if name in module.functions:
            target = (module, name)
        elif name in module.imports:
            source, original = module.imports[name]
            if _APP_DIR in source.parents:
                target = (_module(source), original)
        callee, fname = target
        if callee is None or fname not in callee.functions or (callee.path, fname) in seen:
            continue
        seen.add((callee.path, fname))
        function = callee.functions[fname]
        more_widgets, more_written = _settings_in(callee, function, depth + 1, seen, _loop_values(callee, function))
        widgets.extend(more_widgets)
        written.extend(more_written)
    return widgets, written


def _tab_blocks(module: _Module) -> list[tuple[str, list[str], list[ast.With], ast.FunctionDef]]:
    """Each keyed ``tabs = st.tabs([...], key=K)`` in the module: (K, labels, the ``with tabs[i]`` blocks)."""
    out = []
    for func in module.functions.values():
        for node in ast.walk(func):
            if not (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "tabs"
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                continue
            var = node.targets[0].id
            call = node.value
            labels = module.literal(call.args[0]) if call.args else None
            if isinstance(call.args[0] if call.args else None, ast.Call):  # list(PIPELINE_TABS)
                inner = call.args[0]
                assert isinstance(inner, ast.Call)
                labels = module.literal(inner.args[0]) if inner.args else None
            key = module.literal(next((k.value for k in call.keywords if k.arg == "key"), None))
            if not isinstance(labels, list | tuple) or not isinstance(key, str):
                continue
            blocks = [
                w
                for w in ast.walk(func)
                if isinstance(w, ast.With)
                and any(
                    isinstance(i.context_expr, ast.Subscript)
                    and isinstance(i.context_expr.value, ast.Name)
                    and i.context_expr.value.id == var
                    for i in w.items
                )
            ]
            out.append((key, [str(label) for label in labels], blocks, func))
    return out


@functools.cache
def setting_tab_map() -> dict[str, SettingTab]:
    """Setting (or ``re:`` pattern) -> the tab that draws its widget, for every tabbed page.

    A setting drawn on more than one tab keeps the first one in page order. A setting no tab draws
    but one tab saves (``set_param``, for example a picker that stores its selection itself) maps to
    that tab.
    """
    widgets: dict[str, SettingTab] = {}
    written: dict[str, SettingTab] = {}
    for stem, page in TABBED_PAGES.items():
        module = _module(_APP_DIR / "pages" / f"{stem}.py")
        if module is None:
            continue
        for key, labels, blocks, func in _tab_blocks(module):
            loops = _loop_values(module, func)
            for block in blocks:
                index = next(
                    (
                        module.literal(i.context_expr.slice)
                        for i in block.items
                        if isinstance(i.context_expr, ast.Subscript)
                    ),
                    None,
                )
                if not isinstance(index, int) or not 0 <= index < len(labels):
                    continue
                tab = SettingTab(page, key, labels[index])
                drawn, saved = _settings_in(module, block, 0, set(), loops)
                for setting in drawn:
                    widgets.setdefault(setting, tab)
                for setting in saved:
                    written.setdefault(setting, tab)
    return {**{k: v for k, v in written.items() if k not in widgets}, **widgets}


@functools.cache
def page_tabs() -> dict[str, tuple[str, tuple[str, ...]]]:
    """Each keyed tab set: its ``st.tabs`` key -> (page, the tab labels in order)."""
    out: dict[str, tuple[str, tuple[str, ...]]] = {}
    for stem, page in TABBED_PAGES.items():
        module = _module(_APP_DIR / "pages" / f"{stem}.py")
        for key, labels, _blocks, _func in _tab_blocks(module) if module is not None else ():
            out.setdefault(key, (page, tuple(labels)))
    return out


def tab_for_changes(names: set[str] | list[str], page: str) -> SettingTab | None:
    """The tab of ``page`` to open for these changed settings: the one holding most of them (the
    earlier tab on a tie), or None when none of them is on a tab of ``page``."""
    counts: dict[SettingTab, int] = {}
    for name in names:
        tab = setting_tab(name)
        if tab is not None and tab.page == page:
            counts[tab] = counts.get(tab, 0) + 1
    if not counts:
        return None
    order = {key: labels for key, (_page, labels) in page_tabs().items()}
    return max(counts, key=lambda t: (counts[t], -order.get(t.tabs_key, ()).index(t.label)))


def setting_tab(name: str) -> SettingTab | None:
    """The tab that shows setting ``name``, or None when it is not on a tabbed page. An exact key
    wins over a pattern, and a more specific pattern (more literal text) over a looser one."""
    mapping = setting_tab_map()
    if name in mapping:
        return mapping[name]
    patterns = sorted((p for p in mapping if p.startswith("re:")), key=lambda p: len(p.replace(".*", "")), reverse=True)
    for pattern in patterns:
        if re.match(pattern[3:], name):
            return mapping[pattern]
    return None


__all__ = ["TABBED_PAGES", "SettingTab", "page_tabs", "setting_tab", "setting_tab_map", "tab_for_changes"]

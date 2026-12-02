"""The review window itself.

CI installs no Qt binding, so the functional tests below skip there; they are the
local gate. The source guards at the bottom run everywhere and are what actually
protect the invariants that matter — no PySide6 import, no unscoped Qt enums, and
no GPU or napari import at module scope, which is what makes the window usable on
a laptop with neither.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Qt needs an offscreen platform on headless runners.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from bfs2.classification.annotations import AnnotationManager, AnnotationTemplate  # noqa: E402
from bfs2.visualization import contact_sheet as cs  # noqa: E402
from bfs2.visualization.sheet_review import MASK_QC_BAD_MASK  # noqa: E402

# Repository root, so these guards do not depend on pytest's working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
APP_SOURCE = REPO_ROOT / "bfs2/visualization/sheet_review_app.py"
LAUNCHER_SOURCE = REPO_ROOT / "bfs2/scripts/launch_sheet_reviewer.py"
PURE_SOURCES = (
    REPO_ROOT / "bfs2/visualization/sheet_review.py",
    REPO_ROOT / "bfs2/visualization/sheet_geometry.py",
    REPO_ROOT / "bfs2/visualization/sheet_review_keys.py",
)


@pytest.fixture
def review_app():
    """The window module, skipped where no Qt binding exists (CI).

    Importing bfs2.visualization.sheet_review_app pulls in qtpy at module
    scope, and qtpy raises QtBindingsNotFoundError when no binding is
    installed. A test that imports it without this guard *fails* on CI rather
    than skipping -- and a failed Test job uploads no coverage, which shows up
    as a double-digit project-coverage "drop" that has nothing to do with the
    diff.
    """
    pytest.importorskip("qtpy.QtWidgets", exc_type=ImportError)
    from bfs2.visualization import sheet_review_app

    return sheet_review_app


@pytest.fixture
def export(tmp_path):
    """A real 2x2 export plus the annotation set it came from."""
    mask = np.zeros((3, 24, 24), dtype=np.int32)
    for i, (y, x) in enumerate([(2, 2), (2, 12), (12, 2), (12, 12)], start=1):
        mask[1, y : y + 4, x : x + 4] = i
    intensity = np.random.rand(3, 24, 24).astype(np.float32)
    records = [
        cs.ObjectRecord(scene_id="P1", object_id=i, timepoint=1, annotation_class="interphase") for i in range(1, 5)
    ]
    summary = cs.export_contact_sheets(
        records,
        lambda s, t: (intensity, mask),
        output_dir=tmp_path,
        version_name="myset",
        thumb=32,
        grid=(2, 2),
    )
    annotations = tmp_path / "annotations.json"
    manager = AnnotationManager()
    for i in range(1, 5):
        manager.add_annotation(object_id=i, timepoint=1, label="interphase", scene_id="P1")
    manager.save(annotations)
    return summary, annotations


def _window(export):
    from bfs2.visualization.sheet_review_app import open_review_window

    summary, annotations = export
    return open_review_window(summary["csv_path"], annotations, class_shortcuts=AnnotationTemplate().shortcuts)


@pytest.mark.gui
class TestWindow:
    def test_it_constructs_and_selects_the_first_tile(self, qapp, export):
        window = _window(export)
        assert len(window.session.items) == 4
        assert window.session.current.object_id == 1

    def test_an_arrow_key_advances_the_selection(self, qapp, export):
        from qtpy.QtCore import Qt
        from qtpy.QtTest import QTest

        window = _window(export)
        QTest.keyClick(window, Qt.Key.Key_Right)
        assert window.session.current.object_id == 2

    def test_a_class_shortcut_relabels_and_advances(self, qapp, export):
        """Labelling advances so a sheet flows under one hand."""
        from qtpy.QtTest import QTest

        window = _window(export)
        QTest.keyClick(window, "h")  # metaphase in the default template
        assert window.session.items[0].class_label == "metaphase"
        assert window.session.current.object_id == 2

    def test_a_qc_shortcut_flags_without_advancing(self, qapp, export):
        """A flag is a second opinion on the same tile, not a decision to move on."""
        from qtpy.QtTest import QTest

        window = _window(export)
        key = next(k for k, v in window.shortcuts.qc.items() if v == MASK_QC_BAD_MASK)
        QTest.keyClick(window, key)
        assert window.session.items[0].mask_qc == MASK_QC_BAD_MASK
        assert window.session.current.object_id == 1

    def test_backspace_reverts_the_tile(self, qapp, export):
        from qtpy.QtCore import Qt
        from qtpy.QtTest import QTest

        window = _window(export)
        window.session.set_class("metaphase")
        QTest.keyClick(window, Qt.Key.Key_Backspace)
        assert window.session.items[0].class_label == "interphase"

    def test_clicking_a_tile_selects_it(self, qapp, export):
        window = _window(export)
        geometry = window._geometry
        assert geometry is not None, "the export writes a layout sidecar, so this must resolve"
        x, y, w, h = geometry.tile_rect(1, 0)
        page = window.session.page_files()[0]
        window.view.on_tile_clicked(page, *geometry.hit_test(x + w // 2, y + h // 2))
        assert window.session.current.object_id == 3

    def test_the_geometry_comes_from_the_sidecar(self, qapp, export):
        window = _window(export)
        assert window._geometry.layout[:2] == (2, 2)

    def test_appending_writes_a_new_stamped_file(self, qapp, export, monkeypatch):
        from qtpy.QtWidgets import QMessageBox

        monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
        monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)

        summary, annotations = export
        before = annotations.read_bytes()
        window = _window(export)
        window.session.set_class("metaphase", index=0)
        window._on_append()

        assert annotations.read_bytes() == before
        stamped = sorted(annotations.parent.glob("annotations_*.json"))
        assert stamped, "no stamped annotation file was written"
        assert (
            AnnotationManager.load(stamped[-1]).get_annotation(object_id=1, timepoint=1, scene_id="P1") == "metaphase"
        )

    def test_saving_a_csv_writes_class_label(self, qapp, export, monkeypatch):
        from qtpy.QtWidgets import QMessageBox

        monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
        window = _window(export)
        window.session.set_class("metaphase", index=0)
        window._on_save_csv()

        path = window.session.version_dir / "corrections.csv"
        assert path.exists()
        assert "class_label" in pd.read_csv(path).columns


def code_only(path: Path) -> str:
    """Source with comments and string literals removed.

    A guard that greps raw text matches its own explanation of the thing it
    forbids — this file's docstrings name `PySide6` and `Qt.Key_Right` precisely
    to say not to write them — so the guards would fail on correct code and, worse,
    could be silenced by rewording a comment.
    """
    import io
    import tokenize

    kept = []
    with open(path, "rb") as handle:
        for token in tokenize.tokenize(handle.readline):
            if token.type in (tokenize.COMMENT, tokenize.STRING):
                continue
            kept.append(token.string)
    return " ".join(kept)


@pytest.mark.unit
class TestCodeOnly:
    def test_it_strips_comments_and_strings(self, tmp_path):
        """The guard's own tool needs a guard, or a false pass is invisible."""
        path = tmp_path / "sample.py"
        path.write_text('"""PySide6 is forbidden."""\n# also PySide6\nx = "PySide6"\ny = 1\n')
        stripped = code_only(path)
        assert "PySide6" not in stripped
        assert "y" in stripped


@pytest.mark.unit
class TestSourceGuards:
    """Run everywhere, including CI where no Qt binding exists."""

    def test_qt_is_reached_only_through_qtpy(self):
        source = code_only(APP_SOURCE)
        assert "PySide6" not in source
        assert "PyQt" not in source

    def test_every_qt_enum_is_scoped(self):
        """PySide6 resolves scoped enums on the class but not on an instance.

        The unscoped spelling raises at runtime, which in a key handler means the
        window dies on the first keypress rather than at construction.

        The rule: a Capitalised attribute on these classes must be followed by
        another attribute — `Qt.Key.Key_Right` is scoped, `Qt.Key_Right` is not.
        Only capitalised names, because Qt enum members are capitalised while
        methods are lowerCamelCase, and `QMessageBox.information(...)` is a
        static method that must not be flagged.
        """
        source = code_only(APP_SOURCE)
        for qt_class in ("Qt", "QImage", "QMessageBox", "QPalette", "QAbstractItemView", "QSizePolicy"):
            unscoped = re.findall(rf"\b{qt_class} \. ([A-Z]\w*)\b(?! \.)", source)
            assert not unscoped, f"unscoped {qt_class} enum(s): {unscoped}"

    def test_the_guard_would_catch_an_unscoped_enum(self, tmp_path):
        """Proves the rule above can fail, so a green result means something."""
        path = tmp_path / "bad.py"
        path.write_text("from qtpy.QtCore import Qt\nx = Qt.Key_Right\n")
        assert re.findall(r"\bQt \. ([A-Z]\w*)\b(?! \.)", code_only(path)) == ["Key_Right"]
        path.write_text("from qtpy.QtCore import Qt\nx = Qt.Key.Key_Right\n")
        assert re.findall(r"\bQt \. ([A-Z]\w*)\b(?! \.)", code_only(path)) == []

    def test_the_pure_modules_import_no_gui_or_gpu(self):
        """What makes the reviewer work on a laptop with no GPU and no napari."""
        for path in PURE_SOURCES:
            source = code_only(path)
            for forbidden in ("import cupy", "import cellpose", "import napari", "from qtpy"):
                assert forbidden.replace(" ", " ") not in source.replace("import ", "import "), (
                    f"{path} imports {forbidden}"
                )
            for module in ("cupy", "cellpose", "napari", "qtpy"):
                assert not re.search(rf"\b(import|from) {module}\b", source), f"{path} imports {module}"

    def test_the_window_is_not_imported_from_the_package_init(self):
        """Importing bfs2.visualization must not require a Qt binding."""
        init = (REPO_ROOT / "bfs2/visualization/__init__.py").read_text(encoding="utf-8")
        assert "sheet_review_app" not in init

    def test_the_launcher_keeps_the_crash_diagnostics(self):
        """A Qt segfault never reaches the excepthook; without these the log is empty."""
        source = code_only(LAUNCHER_SOURCE)
        assert "faulthandler . enable" in source
        assert "line_buffering" in source

    def test_no_guard_reads_source_without_an_explicit_encoding(self):
        """Windows defaults to cp1252; BFS2 source is UTF-8 with em dashes.

        Two guards shipped green on Linux and failed only on Test (Windows) with
        `UnicodeDecodeError: 'charmap' codec can't decode byte 0x9d` — because
        Path.read_text() takes the platform encoding. Every guard that reads
        source must say utf-8, and this catches the next one written without it.
        """
        guard_files = [
            REPO_ROOT / "tests/test_visualization/test_sheet_review_window.py",
            REPO_ROOT / "tests/test_visualization/test_sheet_review_launch.py",
            REPO_ROOT / "tests/test_visualization/test_inspection_focus_order.py",
            REPO_ROOT / "tests/test_ui/test_sheet_reviewer_panel.py",
            REPO_ROOT / "tests/test_classification/test_batch_classifier.py",
            REPO_ROOT / "tests/test_classification/test_annotation_versioning.py",
        ]
        for path in guard_files:
            # code_only, not read_text: this test's own assertion message names
            # the very call it forbids, so a raw-text scan matches itself.
            source = code_only(path)
            assert "read_text ( )" not in source, (
                f"{path.name} calls read_text with no encoding; it will fail on Windows"
            )

    def test_the_cli_subcommand_exists_and_runs_the_launcher(self):
        """The module name now lives in the shared builder, not in each caller."""
        source = (REPO_ROOT / "bfs2/cli.py").read_text(encoding="utf-8")
        assert "def review_sheets(" in source
        assert "build_reviewer_command" in source
        assert "launch_reviewer" in source
        builder = (REPO_ROOT / "bfs2/visualization/sheet_review_launch.py").read_text(encoding="utf-8")
        assert "bfs2.scripts.launch_sheet_reviewer" in builder


@pytest.mark.gui
class TestOpenInNapariButton:
    """The button must never fail at click time for a missing directory."""

    def test_it_is_disabled_and_says_why_without_a_data_source(self, qapp, export):
        from bfs2.visualization.inspection_viewer import InspectionViewer
        from bfs2.visualization.sheet_review_app import open_review_window

        summary, annotations = export
        window = open_review_window(
            summary["csv_path"],
            annotations,
            inspector=InspectionViewer(raw_source=None, mask_source=None),
        )
        assert not window.napari_button.isEnabled()
        assert "--raw_dir" in window.napari_button.toolTip()

    def test_no_inspector_at_all_also_disables_it(self, qapp, export):
        window = _window(export)
        assert not window.napari_button.isEnabled()
        assert window.napari_button.toolTip()

    def test_it_is_enabled_when_a_source_is_given(self, qapp, export, tmp_path):
        from bfs2.visualization.inspection_viewer import InspectionViewer
        from bfs2.visualization.sheet_review_app import open_review_window

        summary, annotations = export
        window = open_review_window(
            summary["csv_path"],
            annotations,
            inspector=InspectionViewer(raw_source=None, mask_source=tmp_path),
        )
        assert window.napari_button.isEnabled()

    def test_a_failed_load_warns_instead_of_ending_the_review(self, qapp, export, monkeypatch):
        """Napari failing on one object must not cost the session's other edits."""
        from qtpy.QtWidgets import QMessageBox

        from bfs2.visualization.inspection_viewer import InspectionViewer
        from bfs2.visualization.sheet_review_app import open_review_window

        warned = []
        monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warned.append(a))

        summary, annotations = export
        inspector = InspectionViewer(raw_source=None, mask_source="/nonexistent")
        monkeypatch.setattr(inspector, "show", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no such scene")))
        window = open_review_window(summary["csv_path"], annotations, inspector=inspector)
        window.session.set_class("metaphase", index=0)
        window._on_open_in_napari()

        assert warned, "a failed load must be reported"
        assert window.session.items[0].class_label == "metaphase"


@pytest.mark.unit
class TestResegContext:
    """Whether re-segmentation is offered, and why not when it is not."""

    def test_it_is_unconfigured_without_a_project_root(self):
        from bfs2.visualization.reseg_context import ResegContext

        context = ResegContext()
        assert not context.configured and not context.available
        assert "--project_root" in context.reason

    def test_a_variant_without_a_root_is_still_unconfigured(self):
        from bfs2.visualization.reseg_context import ResegContext

        context = ResegContext(segmented_variant="v_3d_flows")
        assert not context.configured

    def test_a_configured_context_reports_the_missing_dependency(self, tmp_path, monkeypatch):
        """Configured but no CuPy must say so, not read as 'nothing to split'."""
        import importlib.util

        from bfs2.visualization import reseg_context as module

        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "cupy" else object())
        context = module.ResegContext(project_root=tmp_path, segmented_variant="v_3d_flows")
        assert context.configured
        assert not context.available
        assert "cupy" in context.reason

    def test_resolve_returns_none_when_unconfigured(self):
        from bfs2.visualization.reseg_context import ResegContext

        assert ResegContext().resolve("P1", 1, 5) is None

    def test_it_carries_the_settings_it_was_built_with(self, tmp_path):
        from bfs2.segmentation.reseg_settings import ResegSettings
        from bfs2.visualization.reseg_context import ResegContext

        settings = ResegSettings().with_role("nuclei", cellprob_threshold=-2.0)
        context = ResegContext(project_root=tmp_path, segmented_variant="v", settings=settings)
        assert context.settings.nuclei.cellprob_threshold == -2.0


@pytest.mark.gui
class TestResegPanel:
    def test_the_panel_is_absent_without_a_reseg_context(self, qapp, export):
        window = _window(export)
        assert window.reseg_panel is None

    def test_an_unavailable_context_disables_the_actions_and_says_why(self, qapp, export, tmp_path):
        """The actions, not the whole box.

        Disabling the group box hid the explanation, because Qt does not deliver
        tooltips for disabled widgets -- so the panel went grey with nothing on
        screen saying why.
        """
        from bfs2.visualization.reseg_context import ResegContext
        from bfs2.visualization.sheet_review_app import open_review_window

        summary, annotations = export
        window = open_review_window(summary["csv_path"], annotations, reseg=ResegContext())
        assert window.reseg_panel is not None
        assert not window.reseg_panel.run_button.isEnabled()
        assert "--project_root" in window.reseg_panel.status.text()

    def test_nothing_can_be_approved_before_a_proposal(self, qapp, export):
        from bfs2.visualization.reseg_context import ResegContext
        from bfs2.visualization.sheet_review_app import open_review_window

        summary, annotations = export
        window = open_review_window(summary["csv_path"], annotations, reseg=ResegContext())
        assert not window.reseg_panel.approve_button.isEnabled()

    def test_the_panel_edits_reach_the_settings(self, qapp, export, tmp_path):
        """A panel whose values never leave it is a placebo."""
        from bfs2.segmentation.reseg_settings import ResegSettings
        from bfs2.visualization.reseg_context import ResegContext
        from bfs2.visualization.sheet_review_app import open_review_window

        summary, annotations = export
        base = ResegSettings(padding=(2, 3, 4), min_overlap_ratio=0.7)
        window = open_review_window(
            summary["csv_path"],
            annotations,
            reseg=ResegContext(project_root=tmp_path, segmented_variant="v", settings=base),
        )
        window.reseg_panel.role_forms["nuclei"].cellprob.setValue(-3.0)
        window.reseg_panel.role_forms["nuclei"].min_size.setValue(250)

        tuned = window.reseg_panel.current_settings(base)
        assert tuned.nuclei.cellprob_threshold == -3.0
        assert tuned.nuclei.min_size == 250
        # Settings the panel does not show keep the project's values rather than
        # silently reverting to the dataclass defaults.
        assert tuned.padding == (2, 3, 4)
        assert tuned.min_overlap_ratio == 0.7

    def test_a_zero_split_proposal_cannot_be_approved(self, qapp, export, tmp_path):
        """The failure mode this whole flow is built around."""
        from bfs2.segmentation.reseg_review import ResegProposal, ResegTarget
        from bfs2.segmentation.reseg_settings import ResegSettings
        from bfs2.visualization.reseg_context import ResegContext
        from bfs2.visualization.sheet_review_app import open_review_window

        summary, annotations = export
        window = open_review_window(
            summary["csv_path"],
            annotations,
            reseg=ResegContext(project_root=tmp_path, segmented_variant="v"),
        )
        target = ResegTarget("P1", 1, 5, tmp_path / "m.tif", tmp_path / "v.tif", tmp_path / "o.tif")
        failed = ResegProposal(
            target=target,
            original=np.zeros((2, 2, 2), dtype=np.uint16),
            corrected=np.zeros((2, 2, 2), dtype=np.uint16),
            n_split=0,
            new_ids=[],
            settings=ResegSettings(),
        )
        window._on_reseg_finished({"nuclei": failed})

        assert window._proposal is None
        assert not window.reseg_panel.approve_button.isEnabled()
        assert "did not split" in window.reseg_panel.status.text()


@pytest.mark.gui
class TestAssignFromNapari:
    def test_a_class_pressed_in_napari_lands_in_the_session(self, qapp, export, tmp_path):
        from bfs2.visualization.inspection_viewer import InspectionViewer
        from bfs2.visualization.sheet_review_app import open_review_window

        summary, annotations = export
        window = open_review_window(
            summary["csv_path"],
            annotations,
            class_shortcuts=AnnotationTemplate().shortcuts,
            inspector=InspectionViewer(raw_source=None, mask_source=tmp_path),
        )
        window._assign_class_from_viewer("metaphase")
        assert window.session.items[0].class_label == "metaphase"
        assert window.session.items[0].reviewed

    def test_assigning_from_napari_does_not_advance(self, qapp, export, tmp_path):
        """Advancing would leave napari showing the previous object while this
        window reports the next one — the two disagreeing about what is reviewed."""
        from bfs2.visualization.inspection_viewer import InspectionViewer
        from bfs2.visualization.sheet_review_app import open_review_window

        summary, annotations = export
        window = open_review_window(
            summary["csv_path"],
            annotations,
            class_shortcuts=AnnotationTemplate().shortcuts,
            inspector=InspectionViewer(raw_source=None, mask_source=tmp_path),
        )
        before = window.session.current.object_id
        window._assign_class_from_viewer("metaphase")
        assert window.session.current.object_id == before

    def test_the_shortcuts_are_handed_to_the_inspector(self, qapp, export, tmp_path):
        from bfs2.visualization.inspection_viewer import InspectionViewer
        from bfs2.visualization.sheet_review_app import open_review_window

        summary, annotations = export
        inspector = InspectionViewer(raw_source=None, mask_source=tmp_path)
        open_review_window(
            summary["csv_path"],
            annotations,
            class_shortcuts=AnnotationTemplate().shortcuts,
            inspector=inspector,
        )
        assert inspector._class_shortcuts == AnnotationTemplate().shortcuts
        assert inspector._on_class is not None


@pytest.mark.unit
class TestLegend:
    """Nothing else on screen says what 'h' does or why a tile is outlined red."""

    def _map(self, review_app):
        from bfs2.classification.annotations import AnnotationTemplate
        from bfs2.visualization.sheet_review_keys import resolve_shortcuts

        return resolve_shortcuts(AnnotationTemplate().shortcuts)

    def test_every_class_key_is_listed(self, review_app):
        from bfs2.visualization.sheet_review_app import build_legend_html

        resolved = self._map(review_app)
        html = build_legend_html(resolved)
        for key, name in resolved.classes.items():
            assert f"<b>{key.upper()}</b>" in html
            assert name in html

    def test_every_qc_key_is_listed_where_it_actually_ended_up(self, review_app):
        """A legend that disagrees with the keyboard is worse than none."""
        from bfs2.visualization.sheet_review_app import build_legend_html

        # A class claims 'x', so bad_mask is displaced to a fallback key.
        resolved = __import__("bfs2.visualization.sheet_review_keys", fromlist=["resolve_shortcuts"]).resolve_shortcuts(
            {"x": "mystery"}
        )
        html = build_legend_html(resolved)
        moved_key = next(k for k, v in resolved.qc.items() if v == MASK_QC_BAD_MASK)
        assert f"<b>{moved_key.upper()}</b>" in html
        assert "Moved to avoid a class key" in html

    def test_the_outline_colours_are_the_ones_actually_drawn(self, review_app):
        """Hardcoding the swatches would let them drift from the boxes."""
        from bfs2.visualization.contact_sheet import DISAGREEMENT_RGB, UNCERTAIN_RGB
        from bfs2.visualization.sheet_review_app import (
            SELECTION_RGB,
            SUGGESTION_RGB,
            build_legend_html,
        )

        html = build_legend_html(self._map(review_app))
        for rgb in (SELECTION_RGB, SUGGESTION_RGB, DISAGREEMENT_RGB, UNCERTAIN_RGB):
            assert f"rgb{rgb}" in html

    def test_each_outline_has_a_plain_english_meaning(self, review_app):
        from bfs2.visualization.sheet_review_app import build_legend_html

        html = build_legend_html(self._map(review_app))
        for meaning in ("current tile", "suggested QC flag", "disagree", "uncertain"):
            assert meaning in html

    def test_the_canvas_and_navigation_keys_are_documented(self, review_app):
        from bfs2.visualization.sheet_review_app import build_legend_html

        html = build_legend_html(self._map(review_app))
        for token in ("wheel", "drag", "pan", "zoom", "fit page", "PgUp", "Backspace"):
            assert token in html

    def test_class_colours_are_shown_when_the_template_has_them(self, review_app):
        from bfs2.visualization.sheet_review_app import build_legend_html

        html = build_legend_html(self._map(review_app), class_colors={"metaphase": "#FF4500"})
        assert "#FF4500" in html

    def test_it_survives_a_template_with_no_shortcuts(self, review_app):
        from bfs2.visualization.sheet_review_app import build_legend_html
        from bfs2.visualization.sheet_review_keys import resolve_shortcuts

        html = build_legend_html(resolve_shortcuts(None))
        assert "no template shortcuts" in html


@pytest.mark.gui
class TestCanvasNavigation:
    """Zoom, pan, and the click-vs-drag split — reported as unusable in practice."""

    def _view(self, qapp, export):
        window = _window(export)
        return window, window.view

    # Small fakes rather than real QWheelEvent/QMouseEvent: their constructor
    # signatures differ across bindings, and what is under test is the
    # click-vs-drag and zoom-anchor logic, not Qt's event classes.
    class _Wheel:
        def __init__(self, dy, pos=(50, 50)):
            from qtpy.QtCore import QPoint, Qt

            self._dy, self._pos = dy, QPoint(*pos)
            self._mods = Qt.KeyboardModifier.NoModifier
            self.accepted = False

        def angleDelta(self):
            from qtpy.QtCore import QPoint

            return QPoint(0, self._dy)

        def position(self):
            from qtpy.QtCore import QPointF

            return QPointF(self._pos)

        def modifiers(self):
            return self._mods

        def accept(self):
            self.accepted = True

        def ignore(self):
            pass

    class _Mouse:
        def __init__(self, pos):
            from qtpy.QtCore import QPointF, Qt

            self._pos = QPointF(*pos)
            self._button = Qt.MouseButton.LeftButton

        def position(self):
            return self._pos

        def button(self):
            return self._button

    def test_the_wheel_zooms(self, qapp, export):
        _window_, view = self._view(qapp, export)
        before = view.scale
        view.wheelEvent(self._Wheel(120))
        assert view.scale > before
        view.wheelEvent(self._Wheel(-120))
        assert view.scale == pytest.approx(before)

    def test_zoom_is_clamped_at_both_ends(self, qapp, export):
        from bfs2.visualization.sheet_review_app import MAX_SCALE, MIN_SCALE

        _window_, view = self._view(qapp, export)
        view.set_scale(1000.0)
        assert view.scale == MAX_SCALE
        view.set_scale(0.0001)
        assert view.scale == MIN_SCALE

    def test_a_click_still_selects_after_zooming(self, qapp, export):
        """The hit test divides by the scale; forgetting that breaks every click."""
        window, view = self._view(qapp, export)
        view.set_scale(2.0)
        x, y, w, h = window._geometry.tile_rect(1, 0)
        centre = ((x + w // 2) * view.scale, (y + h // 2) * view.scale)

        view.mousePressEvent(self._Mouse(centre))
        view.mouseReleaseEvent(self._Mouse(centre))

        assert window.session.current.object_id == 3

    def test_a_drag_pans_instead_of_selecting(self, qapp, export):
        """A drag that also selected would reclassify whatever it started on."""
        window, view = self._view(qapp, export)
        before = window.session.current.object_id

        view.mousePressEvent(self._Mouse((10, 10)))
        view.mouseMoveEvent(self._Mouse((60, 60)))
        view.mouseReleaseEvent(self._Mouse((60, 60)))

        assert window.session.current.object_id == before, "a pan must not select"

    def test_a_small_wobble_is_still_a_click(self, qapp, export):
        """A hand tremor below the threshold must not swallow the selection."""
        window, view = self._view(qapp, export)
        x, y, w, h = window._geometry.tile_rect(1, 0)
        start = (x + w // 2, y + h // 2)

        view.mousePressEvent(self._Mouse(start))
        view.mouseMoveEvent(self._Mouse((start[0] + 1, start[1] + 1)))
        view.mouseReleaseEvent(self._Mouse((start[0] + 1, start[1] + 1)))

        assert window.session.current.object_id == 3, "a 1px wobble should still select"

    def test_fit_page_shows_the_whole_sheet(self, qapp, export):
        window, view = self._view(qapp, export)
        window._fit_page()
        assert view.width() <= window.scroll.viewport().width() + 4
        assert view.height() <= window.scroll.viewport().height() + 4

    def test_the_zoom_readout_follows_the_scale(self, qapp, export):
        window, view = self._view(qapp, export)
        view.set_scale(0.5)
        assert window.zoom_label.text() == "50%"

    def test_the_scaled_draw_is_smoothed_before_it_happens(self, qapp, export, monkeypatch):
        """Nearest-neighbour downscaling turns a fit-to-page sheet into noise.

        Order matters as much as presence: setting the hint after drawPixmap
        leaves the draw itself unsmoothed, and the source still mentions it.
        """
        from qtpy.QtGui import QPainter

        from bfs2.visualization import sheet_review_app as app

        calls: list[str] = []

        class Recorder:
            # The production code names the enum off the class it was handed.
            RenderHint = QPainter.RenderHint

            def __init__(self, _device):
                pass

            def setRenderHint(self, hint, on=True):
                if hint == QPainter.RenderHint.SmoothPixmapTransform and on:
                    calls.append("smooth")

            def drawPixmap(self, *_args):
                calls.append("draw")

            def setPen(self, *_args):
                pass

            def drawRect(self, *_args):
                pass

            def end(self):
                pass

        monkeypatch.setattr(app, "QPainter", Recorder)
        _window_, view = self._view(qapp, export)
        view.paintEvent(None)

        assert "draw" in calls, "the page was never drawn"
        assert calls.index("smooth") < calls.index("draw"), "smoothing must precede the draw"


@pytest.mark.unit
class TestLegendEscaping:
    """The legend is rich text built from an on-disk template — escape it."""

    def _legend(self, review_app, classes, colors=None, qc=None):
        from bfs2.visualization.sheet_review_app import ShortcutMap, build_legend_html

        return build_legend_html(
            ShortcutMap(classes=classes, qc=qc or {"h": "bad_mask"}, displaced=()),
            colors,
        )

    def test_a_class_name_cannot_inject_markup(self, review_app):
        legend = self._legend(review_app, {"m": "mitotic <b>bold</b>"})
        assert "<b>bold</b>" not in legend
        assert "&lt;b&gt;bold&lt;/b&gt;" in legend

    def test_a_colour_cannot_break_out_of_the_style_attribute(self, review_app):
        """The colour lands inside style="..."; an unescaped quote escapes it."""
        legend = self._legend(review_app, {"m": "mitotic"}, {"mitotic": '#fff";background:url(x)'})
        assert '";background' not in legend
        assert "&quot;" in legend

    def test_an_ordinary_legend_is_unchanged(self, review_app):
        legend = self._legend(review_app, {"m": "mitotic"}, {"mitotic": "#ff0000"})
        assert "mitotic" in legend and "#ff0000" in legend


@pytest.mark.unit
class TestCropCheckbox:
    """The bounding-box crop is opt-out, and its state has to reach napari."""

    def _window_with(self, export, tmp_path, calls):
        from bfs2.visualization.inspection_viewer import InspectionViewer
        from bfs2.visualization.sheet_review_app import open_review_window

        summary, annotations = export
        inspector = InspectionViewer(raw_source=None, mask_source=tmp_path)
        inspector.show = lambda *a, **k: calls.append(k) or {}
        return open_review_window(summary["csv_path"], annotations, inspector=inspector)

    def test_it_is_on_by_default(self, qapp, export, tmp_path):
        """It exists because the full volume is unreadable for many objects."""
        window = self._window_with(export, tmp_path, [])
        assert window.crop_layers.isChecked()

    def test_the_checkbox_state_reaches_the_inspector(self, qapp, export, tmp_path):
        calls: list[dict] = []
        window = self._window_with(export, tmp_path, calls)

        window._on_open_in_napari()
        window.crop_layers.setChecked(False)
        window._on_open_in_napari()

        assert [c["crop"] for c in calls] == [True, False]

    def test_it_is_disabled_when_napari_cannot_be_opened(self, qapp, export):
        window = _window(export)
        assert not window.crop_layers.isEnabled()


@pytest.mark.unit
class TestUnavailableResegPanelExplainsItself:
    """Reported from real use: "the whole re-segmentation box is greyed out".

    It was disabled wholesale, and Qt does not deliver tooltips for disabled
    widgets -- so the reason was on screen in a widget that could not show it.
    """

    def _panel(self, qapp):
        from bfs2.segmentation.reseg_settings import ResegSettings
        from bfs2.visualization.reseg_panel import ResegSettingsPanel

        panel = ResegSettingsPanel(ResegSettings())
        panel.set_unavailable("Re-segmentation needs cupy, which is not installed")
        return panel

    def test_the_reason_is_readable_not_just_a_tooltip(self, qapp):
        panel = self._panel(qapp)
        assert "cupy" in panel.status.text()

    def test_the_settings_stay_editable(self, qapp):
        """Reading and adjusting them is useful on a machine that cannot run it."""
        panel = self._panel(qapp)
        assert panel.isEnabled()
        assert panel.role_forms["nuclei"].cellprob.isEnabled()

    def test_the_actions_are_disabled(self, qapp):
        panel = self._panel(qapp)
        assert not panel.run_button.isEnabled()
        assert not panel.approve_button.isEnabled()

    def test_run_is_not_handed_back_when_a_run_finishes(self, qapp):
        """set_busy(False) must not re-enable what nothing can service."""
        panel = self._panel(qapp)
        panel.set_busy(False)
        assert not panel.run_button.isEnabled()

    def test_a_pending_proposal_cannot_re_enable_approve(self, qapp):
        panel = self._panel(qapp)
        panel.set_proposal_pending(True)
        assert not panel.approve_button.isEnabled()


@pytest.mark.unit
class TestRoleSplitResegPanel:
    """Per-compartment settings, a model per compartment, and harmonisation."""

    def _panel(self, qapp, settings=None):
        from bfs2.segmentation.reseg_settings import ResegSettings
        from bfs2.visualization.reseg_panel import ResegSettingsPanel

        return ResegSettingsPanel(settings or ResegSettings())

    def test_both_compartments_get_their_own_form(self, qapp):
        panel = self._panel(qapp)
        assert sorted(panel.role_forms) == ["cell", "nuclei"]

    def test_each_compartment_has_its_own_model_field(self, qapp):
        from bfs2.segmentation.reseg_settings import ResegSettings
        from bfs2.visualization.reseg_panel import combo_value

        settings = ResegSettings.from_params({"seg_model_nuc": "/w/nuc.pt", "seg_model_cyto": "cpsam"})
        panel = self._panel(qapp, settings)
        # A bundled path is not in the discovered list, so it shows as typed
        # text rather than silently selecting the first entry.
        assert combo_value(panel.role_forms["nuclei"].model) == "/w/nuc.pt"
        assert combo_value(panel.role_forms["cell"].model) == "cpsam"

    def test_the_model_edit_reaches_the_settings(self, qapp):
        from bfs2.segmentation.reseg_settings import ResegSettings

        panel = self._panel(qapp)
        panel.role_forms["cell"].model.setEditText("/w/cyto.pt")
        tuned = panel.current_settings(ResegSettings())
        assert tuned.cell.model == "/w/cyto.pt"
        assert tuned.nuclei.model == ""

    def test_z_and_xy_smoothing_are_separate(self, qapp):
        from bfs2.segmentation.reseg_settings import ResegSettings

        panel = self._panel(qapp)
        panel.role_forms["nuclei"].smooth_z.setValue(3.0)
        panel.role_forms["nuclei"].smooth_xy.setValue(0.0)
        tuned = panel.current_settings(ResegSettings())
        assert tuned.nuclei.flow3d_smooth() == [3.0, 0.0, 0.0]

    def test_equal_z_and_xy_stays_a_scalar(self, qapp):
        """Cellpose validates this argument; a list is not the same call."""
        from bfs2.segmentation.reseg_settings import ResegSettings

        panel = self._panel(qapp)
        panel.role_forms["nuclei"].smooth_z.setValue(1.5)
        panel.role_forms["nuclei"].smooth_xy.setValue(1.5)
        assert panel.current_settings(ResegSettings()).nuclei.flow3d_smooth() == 1.5

    def test_niter_and_normalize_reach_the_settings(self, qapp):
        from bfs2.segmentation.reseg_settings import ResegSettings

        panel = self._panel(qapp)
        panel.role_forms["nuclei"].niter.setValue(400)
        panel.role_forms["nuclei"].normalize.setChecked(False)
        tuned = panel.current_settings(ResegSettings())
        assert tuned.nuclei.niter == 400
        assert tuned.nuclei.normalize is False

    def test_the_compartment_selector_offers_both_together(self, qapp):
        panel = self._panel(qapp)
        options = [panel.roles.itemData(i) for i in range(panel.roles.count())]
        assert ("nuclei", "cell") in options

    def test_the_selected_compartments_reach_the_settings(self, qapp):
        from bfs2.segmentation.reseg_settings import ResegSettings

        panel = self._panel(qapp)
        panel.roles.setCurrentIndex(
            [panel.roles.itemData(i) for i in range(panel.roles.count())].index(("nuclei", "cell"))
        )
        assert panel.current_settings(ResegSettings()).roles == ("nuclei", "cell")

    def test_the_harmonisation_settings_reach_the_settings(self, qapp):
        from bfs2.segmentation.reseg_settings import ResegSettings

        panel = self._panel(qapp)
        panel.harmonize.setChecked(True)
        # The combo shows the Segment page's wording; the stored value is the key.
        from bfs2.visualization.reseg_panel import set_combo_value

        set_combo_value(panel.relabel_mode, "nuclei_by_cell")
        panel.keep_unmatched.setChecked(True)
        tuned = panel.current_settings(ResegSettings())
        assert tuned.harmonize is True
        assert tuned.relabel_mode == "nuclei_by_cell"
        assert tuned.keep_unmatched is True

    def test_settings_the_panel_does_not_show_keep_their_values(self, qapp):
        from bfs2.segmentation.reseg_settings import ResegSettings

        base = ResegSettings(padding=(2, 3, 4), min_overlap_ratio=0.7, batch_size=4)
        tuned = self._panel(qapp, base).current_settings(base)
        assert (tuned.padding, tuned.min_overlap_ratio, tuned.batch_size) == ((2, 3, 4), 0.7, 4)


@pytest.mark.unit
class TestApprovingBothCompartments:
    """When both roles ran they were harmonised against each other, so writing
    one without the other leaves two masks whose ids no longer agree."""

    def _window_with(self, export, tmp_path, proposals):
        from bfs2.visualization.reseg_context import ResegContext
        from bfs2.visualization.sheet_review_app import open_review_window

        summary, annotations = export
        window = open_review_window(
            summary["csv_path"],
            annotations,
            reseg=ResegContext(project_root=tmp_path, segmented_variant="v"),
        )
        window._on_reseg_finished(proposals)
        return window

    def _proposal(self, tmp_path, role, n_split=1):
        from bfs2.segmentation.reseg_review import ResegProposal, ResegTarget
        from bfs2.segmentation.reseg_settings import ResegSettings

        target = ResegTarget(
            "P1", 1, 5, tmp_path / f"{role}.tif", tmp_path / "v.tif", tmp_path / f"out_{role}.tif", role=role
        )
        return ResegProposal(
            target=target,
            original=np.zeros((2, 2, 2), dtype=np.uint16),
            corrected=np.zeros((2, 2, 2), dtype=np.uint16),
            n_split=n_split,
            new_ids=[9] if n_split else [],
            settings=ResegSettings(),
        )

    def test_approving_writes_every_compartment_that_split(self, qapp, export, tmp_path, monkeypatch):
        from bfs2.visualization import sheet_review_app

        written: list = []
        monkeypatch.setattr(sheet_review_app.QMessageBox, "information", staticmethod(lambda *a, **k: None))
        import bfs2.segmentation.reseg_review as rr

        monkeypatch.setattr(
            rr, "approve_resegmentation", lambda p: written.append(p.target.role) or p.target.output_path
        )

        window = self._window_with(
            export,
            tmp_path,
            {"nuclei": self._proposal(tmp_path, "nuclei"), "cell": self._proposal(tmp_path, "cell")},
        )
        window._on_reseg_approve()
        assert sorted(written) == ["cell", "nuclei"]

    def test_a_compartment_that_did_not_split_is_not_written(self, qapp, export, tmp_path, monkeypatch):
        from bfs2.visualization import sheet_review_app

        written: list = []
        monkeypatch.setattr(sheet_review_app.QMessageBox, "information", staticmethod(lambda *a, **k: None))
        import bfs2.segmentation.reseg_review as rr

        monkeypatch.setattr(
            rr, "approve_resegmentation", lambda p: written.append(p.target.role) or p.target.output_path
        )

        window = self._window_with(
            export,
            tmp_path,
            {
                "nuclei": self._proposal(tmp_path, "nuclei"),
                "cell": self._proposal(tmp_path, "cell", n_split=0),
            },
        )
        window._on_reseg_approve()
        assert written == ["nuclei"]

    def test_the_nuclei_proposal_is_the_one_shown(self, qapp, export, tmp_path):
        """The object under review is a nucleus; the cell split rides along."""
        window = self._window_with(
            export,
            tmp_path,
            {"cell": self._proposal(tmp_path, "cell"), "nuclei": self._proposal(tmp_path, "nuclei")},
        )
        assert window._proposal.target.role == "nuclei"


@pytest.mark.unit
class TestResegPanelIsADock:
    """A tall form of a dozen fields that most tiles never need must not take
    that height from the sheet, which is the thing being reviewed."""

    def _window(self, export, tmp_path):
        from bfs2.visualization.reseg_context import ResegContext
        from bfs2.visualization.sheet_review_app import open_review_window

        summary, annotations = export
        return open_review_window(
            summary["csv_path"],
            annotations,
            reseg=ResegContext(project_root=tmp_path, segmented_variant="v"),
        )

    def test_it_is_hidden_on_load(self, qapp, export, tmp_path):
        window = self._window(export, tmp_path)
        assert window.reseg_dock is not None
        assert not window.reseg_dock.isVisible()

    def test_it_is_not_in_the_central_column(self, qapp, export, tmp_path):
        """In the central layout it competed with the sheet for pixels."""
        window = self._window(export, tmp_path)
        central = window.centralWidget()
        assert window.reseg_panel is not None
        assert not _is_descendant(window.reseg_panel, central)

    def test_it_can_float(self, qapp, export, tmp_path):
        from qtpy.QtWidgets import QDockWidget

        window = self._window(export, tmp_path)
        features = window.reseg_dock.features()
        assert features & QDockWidget.DockWidgetFeature.DockWidgetFloatable
        assert features & QDockWidget.DockWidgetFeature.DockWidgetClosable

    def test_the_toggle_shows_and_hides_it(self, qapp, export, tmp_path):
        window = self._window(export, tmp_path)
        window.reseg_dock.toggleViewAction().trigger()
        assert window.reseg_dock.isVisibleTo(window)
        window.reseg_dock.toggleViewAction().trigger()
        assert not window.reseg_dock.isVisibleTo(window)

    def test_closing_the_dock_leaves_the_toggle_able_to_reopen_it(self, qapp, export, tmp_path):
        """Otherwise the panel's own X button loses it for the session."""
        window = self._window(export, tmp_path)
        window.reseg_dock.toggleViewAction().trigger()
        window.reseg_dock.close()
        assert not window.reseg_toggle.defaultAction().isChecked()
        window.reseg_toggle.defaultAction().trigger()
        assert window.reseg_dock.isVisibleTo(window)

    def test_the_toggle_does_not_take_the_keyboard(self, qapp, export, tmp_path):
        """The arrow keys drive the review; the window owns them."""
        from qtpy.QtCore import Qt

        window = self._window(export, tmp_path)
        assert window.reseg_toggle.focusPolicy() == Qt.FocusPolicy.NoFocus

    def test_no_dock_without_a_reseg_context(self, qapp, export):
        window = _window(export)
        assert window.reseg_dock is None


def _is_descendant(widget, ancestor) -> bool:
    """Whether ``widget`` sits anywhere under ``ancestor`` in the widget tree."""
    node = widget
    while node is not None:
        if node is ancestor:
            return True
        node = node.parentWidget()
    return False


@pytest.mark.unit
class TestModelSelector:
    """A typed name that cellpose does not recognise is substituted with its
    default and only warned about, so a typo silently ran the wrong model."""

    def test_it_offers_the_built_in_names(self, qapp):
        from bfs2.visualization.reseg_panel import model_options

        values = [value for _label, value in model_options("nuclei")]
        assert "cpsam" in values

    def test_bundled_models_are_offered_by_path(self, qapp, tmp_path):
        """The same discovery the Segment page uses, so both offer one list."""
        from bfs2.visualization.reseg_panel import model_options

        weights = tmp_path / "nuclei" / "my_model" / "weights.pt"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"")
        values = [value for _label, value in model_options("nuclei", str(tmp_path))]
        assert str(weights) in values

    def test_the_stored_value_is_used_not_the_label(self, qapp):
        """`built-in: cpsam` is a display label; cellpose would not resolve it."""
        from qtpy.QtWidgets import QComboBox

        from bfs2.visualization.reseg_panel import combo_value

        combo = QComboBox()
        combo.setEditable(True)
        combo.addItem("built-in: cpsam", "cpsam")
        combo.setCurrentIndex(0)
        assert combo_value(combo) == "cpsam"

    def test_a_path_outside_the_bundle_survives(self, qapp):
        from qtpy.QtWidgets import QComboBox

        from bfs2.visualization.reseg_panel import combo_value, set_combo_value

        combo = QComboBox()
        combo.setEditable(True)
        combo.addItem("built-in: cpsam", "cpsam")
        set_combo_value(combo, "/elsewhere/weights.pt")
        assert combo_value(combo) == "/elsewhere/weights.pt"

    def test_each_compartment_labels_its_own_row(self, qapp):
        """Two rows both reading "Model" say nothing about which is which."""
        from bfs2.segmentation.reseg_settings import ResegSettings
        from bfs2.visualization.reseg_panel import ResegSettingsPanel

        panel = ResegSettingsPanel(ResegSettings())
        labels = {role: form.layout().labelForField(form.model).text() for role, form in panel.role_forms.items()}
        assert labels == {"nuclei": "Nuclei model", "cell": "Cell model"}


@pytest.mark.unit
class TestAnnotatedAndFlaggedOutlines:
    """Without these the only way to tell an annotated tile from an untouched
    one was to step onto it and read the info line."""

    def test_a_class_colour_clear_of_the_reserved_set_is_kept(self, review_app):
        assert review_app.distinct_from_reserved((10, 200, 10)) == (10, 200, 10)

    def test_a_class_colour_that_collides_with_the_selection_is_moved(self, review_app):
        """Otherwise "annotated" and "current tile" draw the same box."""
        moved = review_app.distinct_from_reserved(review_app.SELECTION_RGB)
        assert moved != review_app.SELECTION_RGB

    def test_every_reserved_colour_is_escaped(self, review_app):
        for reserved in review_app.RESERVED_RGB:
            moved = review_app.distinct_from_reserved(reserved)
            separation = min(
                sum(abs(a - b) for a, b in zip(moved, other, strict=True)) for other in review_app.RESERVED_RGB
            )
            assert separation >= review_app.MIN_RGB_SEPARATION, f"{reserved} -> {moved} is still too close"

    def test_hex_parsing_survives_junk(self, review_app):
        assert review_app.rgb_from_hex("#ff0000") == (255, 0, 0)
        assert review_app.rgb_from_hex("#f00") == (255, 0, 0)
        assert review_app.rgb_from_hex("not a colour") == (200, 200, 200)

    def test_each_qc_flag_has_its_own_colour(self, review_app):
        from bfs2.visualization.sheet_review import MASK_QC_VALUES

        flags = [f for f in MASK_QC_VALUES if f]
        colours = [review_app.qc_rgb(f) for f in flags]
        assert len(set(colours)) == len(colours), "two QC flags draw the same outline"

    def test_an_unknown_flag_is_still_drawn(self, review_app):
        """An undrawn flag reads as an unflagged tile."""
        assert review_app.qc_rgb("something_new") == review_app.QC_FALLBACK_RGB

    def test_annotated_tiles_get_a_class_box(self, qapp, export):
        window = _window(export)
        window.session.set_class("metaphase", index=0)
        window._refresh()
        assert window.view._class_boxes, "an annotated tile must be outlined"

    def test_a_flagged_tile_gets_a_dashed_qc_box(self, qapp, export):
        window = _window(export)
        window.session.set_mask_qc(MASK_QC_BAD_MASK)
        window._refresh()
        assert window.view._qc_boxes

    def test_a_tile_can_carry_both(self, qapp, export):
        """A corrected class on a partial nucleus is the common case."""
        window = _window(export)
        window.session.set_class("metaphase", index=0)
        window.session.set_mask_qc(MASK_QC_BAD_MASK)
        window._refresh()
        current = window.session.current
        cell = (current.sheet_file, current.tile_row, current.tile_col)
        assert cell in window.view._class_boxes
        assert cell in window.view._qc_boxes


@pytest.mark.unit
class TestLegendCoversNavigationAndOutlines:
    def test_the_page_keys_are_spelled_out(self, review_app):
        """Reported: the legend does not say how to reach the next sheet page."""
        from bfs2.classification.annotations import AnnotationTemplate
        from bfs2.visualization.sheet_review_keys import resolve_shortcuts

        html = review_app.build_legend_html(resolve_shortcuts(AnnotationTemplate().shortcuts))
        assert "next sheet page" in html
        assert "PgUp / PgDn" in html

    def test_the_class_swatches_use_the_colours_actually_drawn(self, review_app):
        """A key showing one colour while the tile draws another is worse than none."""
        from bfs2.visualization.sheet_review_keys import resolve_shortcuts

        colliding = (
            f"#{review_app.SELECTION_RGB[0]:02x}{review_app.SELECTION_RGB[1]:02x}{review_app.SELECTION_RGB[2]:02x}"
        )
        html = review_app.build_legend_html(resolve_shortcuts({"m": "metaphase"}), {"metaphase": colliding})
        drawn = review_app.distinct_from_reserved(review_app.rgb_from_hex(colliding))
        assert f"rgb{drawn}" in html
        assert "Annotated as" in html

    def test_the_qc_flags_are_shown_visually(self, review_app):
        from bfs2.classification.annotations import AnnotationTemplate
        from bfs2.visualization.sheet_review_keys import resolve_shortcuts

        html = review_app.build_legend_html(resolve_shortcuts(AnnotationTemplate().shortcuts))
        assert "QC flag" in html
        assert f"rgb{review_app.qc_rgb('bad_mask')}" in html


@pytest.mark.unit
class TestReviewedSheetRender:
    """A picture beside the corrections CSV, so the pair is reviewable later."""

    def test_it_writes_one_page_per_sheet(self, qapp, export):
        window = _window(export)
        window.session.set_class("metaphase", index=0)
        written = window.render_reviewed_pages()
        assert written
        assert all(p.exists() and p.stat().st_size > 0 for p in written)

    def test_the_originals_are_untouched(self, qapp, export):
        window = _window(export)
        before = {p: p.stat().st_mtime_ns for p in window.session.version_dir.glob("*.png")}
        window.render_reviewed_pages()
        for path, mtime in before.items():
            assert path.stat().st_mtime_ns == mtime, f"{path.name} was rewritten"

    def test_the_names_mark_them_as_reviewed(self, qapp, export):
        window = _window(export)
        assert all(p.name.endswith("_reviewed.png") for p in window.render_reviewed_pages())

    def test_saving_the_csv_also_renders_them(self, qapp, export, monkeypatch):
        from bfs2.visualization import sheet_review_app

        monkeypatch.setattr(sheet_review_app.QMessageBox, "information", staticmethod(lambda *a, **k: None))
        window = _window(export)
        window.session.set_class("metaphase", index=0)
        window._on_save_csv()
        assert list(window.session.version_dir.glob("*_reviewed.png"))


@pytest.mark.unit
class TestFilmstripLayout:
    """Every sheet laid out left to right, so reaching a tile is zoom-and-click
    rather than paging through sheets you cannot see."""

    class _Pix:
        def __init__(self, w, h):
            self._w, self._h = w, h

        def width(self):
            return self._w

        def height(self):
            return self._h

    def test_pages_are_placed_in_order_left_to_right(self, review_app):
        pages = [("a.png", self._Pix(100, 50), None), ("b.png", self._Pix(200, 60), None)]
        placed = review_app.lay_out_pages(pages, gap=10)
        assert [(p.sheet_file, p.x) for p in placed] == [("a.png", 0), ("b.png", 110)]

    def test_a_page_that_failed_to_load_is_skipped_not_left_as_a_hole(self, review_app):
        pages = [("a.png", self._Pix(100, 50), None), ("bad.png", None, None), ("c.png", self._Pix(80, 50), None)]
        placed = review_app.lay_out_pages(pages, gap=10)
        assert [p.sheet_file for p in placed] == ["a.png", "c.png"]
        assert placed[1].x == 110

    def test_each_page_owns_its_x_range(self, review_app):
        placed = review_app.lay_out_pages(
            [("a.png", self._Pix(100, 50), None), ("b.png", self._Pix(100, 50), None)], gap=10
        )
        assert placed[0].contains(99) and not placed[0].contains(100)
        assert placed[1].contains(110) and not placed[1].contains(109)

    def test_the_window_lays_out_every_page(self, qapp, export):
        window = _window(export)
        assert len(window.view._pages) == len(window.session.page_files())

    def test_a_click_on_a_later_page_selects_that_page_s_tile(self, qapp, review_app):
        """The filmstrip offset must come off before hit testing.

        Left in, every click past the first page lands on a tile of the wrong
        page -- which presents as tiles selecting the wrong object, not as a
        layout bug, so it is worth pinning directly.
        """
        from qtpy.QtGui import QPixmap

        from bfs2.visualization.sheet_geometry import SheetGeometry

        geometry = SheetGeometry(thumb=32, gap=4, rows=2, cols=2, caption_h=0, tile_w=100, tile_h=100)
        pixmap = QPixmap(210, 210)
        view = review_app.SheetPageView()
        view.set_pages(review_app.lay_out_pages([("a.png", pixmap, geometry), ("b.png", pixmap, geometry)], gap=48))

        clicks = []
        view.on_tile_clicked = lambda sheet, row, col: clicks.append((sheet, row, col))

        second = view._pages[1]
        x, y, w, h = geometry.tile_rect(1, 1)
        view.mousePressEvent(self._Mouse((second.x + x + w // 2, y + h // 2)))
        view.mouseReleaseEvent(self._Mouse((second.x + x + w // 2, y + h // 2)))

        assert clicks == [("b.png", 1, 1)], "the click landed on the wrong page or the wrong tile"

    class _Mouse:
        def __init__(self, pos):
            from qtpy.QtCore import QPointF, Qt

            self._pos = QPointF(*pos)
            self._button = Qt.MouseButton.LeftButton

        def position(self):
            return self._pos

        def button(self):
            return self._button

    def test_outlines_cover_every_page_not_just_the_visible_one(self, qapp, export):
        window = _window(export)
        window.session.set_class("metaphase", index=0)
        window.session.set_class("metaphase", index=len(window.session.items) - 1)
        window._refresh()
        pages_outlined = {cell[0] for cell in window.view._class_boxes}
        assert len(pages_outlined) >= 1
        assert all(isinstance(cell[0], str) for cell in window.view._class_boxes)

    def test_selection_carries_its_page(self, qapp, export):
        window = _window(export)
        window._refresh()
        assert window.view._selected[0] == window.session.current.sheet_file

    def test_fit_all_is_no_larger_than_fit_page(self, qapp, export):
        """The overview must zoom out at least as far as one page does."""
        window = _window(export)
        window.resize(900, 700)
        window._fit_page()
        page_scale = window.view.scale
        window._fit_all()
        assert window.view.scale <= page_scale + 1e-9


@pytest.mark.unit
class TestSheetSetAndClassPickers:
    """Reported: only the disagreement sheets were reachable, because a session
    was scoped to the one index CSV the window was launched against."""

    def _exports(self, tmp_path):
        """Three exports side by side, as a real project has."""
        import pandas as pd

        root = tmp_path / "contact_sheets"
        made = {}
        flavours = {
            "annotations_v1": {"annotation_class": ["metaphase", "interphase"], "prediction_class": ["", ""]},
            "predictions_v1": {"annotation_class": ["", ""], "prediction_class": ["metaphase", "interphase"]},
            "disagreements_v1": {
                "annotation_class": ["metaphase", "interphase"],
                "prediction_class": ["anaphase", "metaphase"],
            },
        }
        for name, columns in flavours.items():
            version = root / name
            version.mkdir(parents=True)
            frame = pd.DataFrame(
                {
                    "scene_id": ["P1", "P1"],
                    "object_id": [1, 2],
                    "timepoint": [1, 1],
                    "sheet_file": ["metaphase/s0.png", "interphase/s0.png"],
                    "sheet_class": ["metaphase", "interphase"],
                    "tile_row": [0, 0],
                    "tile_col": [0, 1],
                    **columns,
                }
            )
            frame.to_csv(version / "contact_sheet_index.csv", index=False)
            made[name] = version / "contact_sheet_index.csv"
        return made

    def test_every_export_is_offered(self, tmp_path):
        from bfs2.visualization.sheet_review_launch import discover_sheet_sets

        self._exports(tmp_path)
        found = discover_sheet_sets(tmp_path / "contact_sheets")
        assert {s.flavour for s in found} == {"annotations", "predictions", "disagreements"}

    def test_each_is_labelled_by_what_a_reviewer_calls_it(self, tmp_path):
        from bfs2.visualization.sheet_review_launch import discover_sheet_sets

        self._exports(tmp_path)
        labels = {s.flavour: s.label for s in discover_sheet_sets(tmp_path / "contact_sheets")}
        assert labels["annotations"].startswith("Training set")
        assert labels["predictions"].startswith("Predictions")

    def test_an_unreadable_export_does_not_hide_the_rest(self, tmp_path):
        from bfs2.visualization.sheet_review_launch import discover_sheet_sets

        self._exports(tmp_path)
        broken = tmp_path / "contact_sheets" / "broken"
        broken.mkdir()
        (broken / "contact_sheet_index.csv").write_bytes(b"\x00\x01 not a csv")
        assert len(discover_sheet_sets(tmp_path / "contact_sheets")) >= 3

    def test_the_training_set_offers_disagreement_as_a_class_folder(self, tmp_path):
        """Those objects ARE training examples the model got wrong; relabelling
        them is the reason to look at them."""
        from bfs2.visualization.sheet_review import load_session
        from bfs2.visualization.sheet_review_launch import (
            DISAGREEMENT_CLASS_VALUE,
            class_options,
            discover_sheet_sets,
        )

        made = self._exports(tmp_path)
        sets = discover_sheet_sets(tmp_path / "contact_sheets")
        session, _restored = load_session(made["annotations_v1"], tmp_path / "annotations.json")
        values = [value for _label, value in class_options(session, sets)]
        assert DISAGREEMENT_CLASS_VALUE in values

    def test_a_predictions_set_does_not_offer_it(self, tmp_path):
        from bfs2.visualization.sheet_review import load_session
        from bfs2.visualization.sheet_review_launch import (
            DISAGREEMENT_CLASS_VALUE,
            class_options,
            discover_sheet_sets,
        )

        made = self._exports(tmp_path)
        sets = discover_sheet_sets(tmp_path / "contact_sheets")
        session, _restored = load_session(made["predictions_v1"], tmp_path / "annotations.json")
        assert DISAGREEMENT_CLASS_VALUE not in [v for _l, v in class_options(session, sets)]

    def test_every_class_comes_first(self, tmp_path):
        from bfs2.visualization.sheet_review import load_session
        from bfs2.visualization.sheet_review_launch import class_options, discover_sheet_sets

        made = self._exports(tmp_path)
        session, _restored = load_session(made["annotations_v1"], tmp_path / "annotations.json")
        options = class_options(session, discover_sheet_sets(tmp_path / "contact_sheets"))
        assert options[0] == ("All classes", "")
        assert ("metaphase", "metaphase") in options

    def test_filtering_hides_pages_without_dropping_items(self, qapp, export):
        """A correction made under one filter must still be saved under another."""
        window = _window(export)
        before = len(window.session.items)
        window._class_filter = "no_such_class"
        window._build_filmstrip()
        assert window.view._pages == []
        assert len(window.session.items) == before


@pytest.mark.unit
class TestPanelMatchesTheSegmentPage:
    """Reported: the boundary-mode names did not match the BFS GUI's, and the
    anisotropy settings were missing entirely."""

    def _panel(self, qapp):
        from bfs2.segmentation.reseg_settings import ResegSettings
        from bfs2.visualization.reseg_panel import ResegSettingsPanel

        return ResegSettingsPanel(ResegSettings())

    def test_boundary_modes_are_the_ones_the_orchestrator_acts_on(self, qapp):
        """dilate/erode were not boundary modes at all -- a silent no-op."""
        from bfs2.types.requests import BOUNDARY_MODES
        from bfs2.visualization.reseg_panel import BOUNDARY_OPTIONS

        assert set(BOUNDARY_OPTIONS) == set(BOUNDARY_MODES)

    def test_boundary_labels_match_the_segment_page(self, qapp):
        from bfs2.visualization.reseg_panel import BOUNDARY_OPTIONS

        assert BOUNDARY_OPTIONS["shave"] == "Shave nuclei to cell bounds"
        assert BOUNDARY_OPTIONS["reassign"] == "Reassign to neighbors"
        assert BOUNDARY_OPTIONS["expand_cells"] == "Expand cells to contain nuclei"

    def test_expand_cells_survives_the_boundary_combo(self, qapp):
        from bfs2.segmentation.reseg_settings import ResegSettings
        from bfs2.visualization.reseg_panel import set_combo_value

        panel = self._panel(qapp)
        set_combo_value(panel.boundary_mode, "expand_cells")
        assert panel.current_settings(ResegSettings()).boundary_mode == "expand_cells"

    def test_relabel_modes_match_the_segment_page(self, qapp):
        from bfs2.visualization.reseg_panel import RELABEL_OPTIONS

        assert set(RELABEL_OPTIONS) == {"cell_by_nuclei", "nuclei_by_cell", "nuclei_by_cell_expand", "none"}

    def test_the_stored_value_is_the_key_not_the_label(self, qapp):
        from bfs2.segmentation.reseg_settings import ResegSettings
        from bfs2.visualization.reseg_panel import set_combo_value

        panel = self._panel(qapp)
        set_combo_value(panel.boundary_mode, "shave")
        assert panel.current_settings(ResegSettings()).boundary_mode == "shave"

    def test_the_anisotropy_override_is_offered(self, qapp):
        from bfs2.segmentation.reseg_settings import ResegSettings

        panel = self._panel(qapp)
        panel.anisotropy_override.setChecked(True)
        panel.anisotropy_value.setValue(3.125)
        tuned = panel.current_settings(ResegSettings())
        assert tuned.anisotropy_override is True
        assert tuned.anisotropy_override_value == pytest.approx(3.125)

    def test_the_value_box_follows_the_checkbox(self, qapp):
        panel = self._panel(qapp)
        assert not panel.anisotropy_value.isEnabled()
        panel.anisotropy_override.setChecked(True)
        assert panel.anisotropy_value.isEnabled()

    def test_the_override_wins_over_the_computed_ratio(self, qapp):
        from bfs2.segmentation.reseg_settings import ResegSettings

        computed = 2.0
        assert ResegSettings().resolve_anisotropy(computed) == computed
        overridden = ResegSettings(anisotropy_override=True, anisotropy_override_value=3.125)
        assert overridden.resolve_anisotropy(computed) == pytest.approx(3.125)

    def test_it_reads_the_same_csv_keys_the_segment_step_does(self, qapp):
        from bfs2.segmentation.reseg_settings import ResegSettings

        settings = ResegSettings.from_params(
            {"seg_anisotropy_override": "true", "seg_anisotropy_override_value": "4.5", "seg_boundary_mode": "shave"}
        )
        assert settings.anisotropy_override is True
        assert settings.anisotropy_override_value == 4.5
        assert settings.boundary_mode == "shave"

    def test_the_crop_padding_is_editable_per_axis(self, qapp):
        """An over-segmented fragment just outside the bounding box is cut off
        by a tight crop, and the retry then cannot reassemble the object."""
        from bfs2.segmentation.reseg_settings import ResegSettings
        from bfs2.visualization.reseg_panel import ResegSettingsPanel

        panel = ResegSettingsPanel(ResegSettings(padding=(2, 3, 4)))
        assert (panel.pad_z.value(), panel.pad_y.value(), panel.pad_x.value()) == (2, 3, 4)
        panel.pad_z.setValue(6)
        assert panel.current_settings(ResegSettings()).padding == (6, 3, 4)


@pytest.mark.unit
class TestOutlinesStayInsideTheirTile:
    """Reported: the outline overlaps tile edges.

    The gutter between tiles is 4px, so a pen straddling the tile boundary
    paints over the neighbour. Measured in pixels rather than asserted from the
    arithmetic, because the arithmetic is exactly what was wrong: x + w is the
    first pixel of the gutter, not the last pixel of the tile.
    """

    def _render(self, review_app, scale=1.0):
        from qtpy.QtGui import QColor, QImage, QPixmap

        from bfs2.visualization.sheet_geometry import SheetGeometry

        geometry = SheetGeometry(rows=2, cols=2, gap=4, tile_w=148, tile_h=97, thumb=48, panel_gap=2, caption_h=49)
        page = QPixmap(4 + 2 * (148 + 4), 4 + 2 * (97 + 4))
        page.fill(QColor(0, 0, 0))
        view = review_app.SheetPageView()
        view.set_pages(review_app.lay_out_pages([("s.png", page, geometry)]))
        # Every outline at once, which is the densest case.
        view.set_class_boxes({("s.png", 0, 0): (0, 255, 0)})
        view.set_qc_boxes({("s.png", 0, 0): (255, 0, 255)})
        view.set_suggestions({("s.png", 0, 0)})
        view.set_selection(("s.png", 0, 0))
        view.set_scale(scale)
        view.resize(view.width(), view.height())
        out = QPixmap(view.size())
        view.render(out)
        return geometry, out.toImage().convertToFormat(QImage.Format.Format_RGB32), view.scale

    def _stray(self, geometry, image, scale):
        x, y, w, h = geometry.tile_rect(0, 0)
        left, top = int(x * scale), int(y * scale)
        right, bottom = int((x + w) * scale), int((y + h) * scale)
        stray = inside = 0
        for py in range(image.height()):
            for px in range(image.width()):
                if image.pixelColor(px, py).value() > 0:
                    if left <= px < right and top <= py < bottom:
                        inside += 1
                    else:
                        stray += 1
        return inside, stray

    def test_no_outline_pixel_lands_in_the_gutter(self, qapp, review_app):
        geometry, image, scale = self._render(review_app)
        inside, stray = self._stray(geometry, image, scale)
        assert inside > 0, "nothing was drawn at all"
        assert stray == 0, f"{stray} outline pixel(s) painted outside the tile, over its neighbour"

    def test_it_holds_when_zoomed_in(self, qapp, review_app):
        """A scaled tile with an unscaled pen is where the bleed reappears."""
        geometry, image, scale = self._render(review_app, scale=2.0)
        _inside, stray = self._stray(geometry, image, scale)
        assert stray == 0, f"{stray} outline pixel(s) outside the tile at 2x"


@pytest.mark.unit
class TestOversizedNucleusOutline:
    """A nucleus well above the typical size in its stack is usually two nuclei
    in one mask, and at a 144px tile the V/V number is four characters."""

    def test_the_threshold_is_where_it_was_asked_for(self, review_app):
        assert review_app.OVERSIZED_VV == 1.5

    def test_an_oversized_tile_is_outlined(self, qapp, export):
        window = _window(export)
        window.session.items[0].relative_nucleus_volume = 1.8
        window._refresh()
        item = window.session.items[0]
        assert (item.sheet_file, item.tile_row, item.tile_col) in window.view._oversized

    def test_a_typical_one_is_not(self, qapp, export):
        window = _window(export)
        window.session.items[0].relative_nucleus_volume = 1.0
        window._refresh()
        item = window.session.items[0]
        assert (item.sheet_file, item.tile_row, item.tile_col) not in window.view._oversized

    def test_the_threshold_is_inclusive(self, qapp, export):
        window = _window(export)
        window.session.items[0].relative_nucleus_volume = 1.5
        window._refresh()
        item = window.session.items[0]
        assert (item.sheet_file, item.tile_row, item.tile_col) in window.view._oversized

    def test_an_unmeasured_ratio_is_not_flagged(self, qapp, export):
        window = _window(export)
        window.session.items[0].relative_nucleus_volume = None
        window._refresh()
        assert not window.view._oversized

    def test_its_colour_is_distinct_from_the_other_outlines(self, review_app):
        others = [*review_app.RESERVED_RGB, *review_app.QC_RGB.values()]
        assert review_app.OVERSIZED_RGB not in others

    def test_the_legend_explains_it(self, review_app):
        from bfs2.classification.annotations import AnnotationTemplate
        from bfs2.visualization.sheet_review_keys import resolve_shortcuts

        html = review_app.build_legend_html(resolve_shortcuts(AnnotationTemplate().shortcuts))
        assert "two nuclei in one mask" in html
        assert f"rgb{review_app.OVERSIZED_RGB}" in html

    def test_it_still_stays_inside_its_tile(self, qapp, review_app):
        """It is the outermost outline, so it is the one that can bleed."""
        from qtpy.QtGui import QColor, QImage, QPixmap

        from bfs2.visualization.sheet_geometry import SheetGeometry

        geometry = SheetGeometry(rows=2, cols=2, gap=4, tile_w=148, tile_h=97, thumb=48, panel_gap=2, caption_h=49)
        page = QPixmap(4 + 2 * (148 + 4), 4 + 2 * (97 + 4))
        page.fill(QColor(0, 0, 0))
        view = review_app.SheetPageView()
        view.set_pages(review_app.lay_out_pages([("s.png", page, geometry)]))
        view.set_oversized({("s.png", 0, 0)})
        view.resize(view.width(), view.height())
        out = QPixmap(view.size())
        view.render(out)
        image = out.toImage().convertToFormat(QImage.Format.Format_RGB32)

        x, y, w, h = geometry.tile_rect(0, 0)
        stray = sum(
            1
            for py in range(image.height())
            for px in range(image.width())
            if image.pixelColor(px, py).value() > 0 and not (x <= px < x + w and y <= py < y + h)
        )
        assert stray == 0, f"{stray} pixel(s) of the oversized outline landed outside the tile"

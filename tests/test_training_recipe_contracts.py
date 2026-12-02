"""Prevent recipe presets and examples from drifting away from executable BFS controls."""

from __future__ import annotations

import ast
import csv
import re
import shlex
import shutil
from pathlib import Path

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS, PARAMS_COLUMNS
from bfs2.config.params_io import load_params_csv, migrate_params_csv
from bfs2.plugins import builtin_plugins_dir, discover_all_plugins

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "docs/workflows/training"
PRESETS = sorted((TRAINING / "configs").glob("*.csv"))
SECTIONS = (
    "What this recipe gives you",
    "Sample expectations",
    "Starter configuration",
    "GUI walkthrough",
    "CLI alternative",
    "Verification checklist",
    "Common pitfalls",
    "Next steps",
)


@pytest.fixture(scope="module")
def plugins():
    return discover_all_plugins(builtin_plugins_dir())


@pytest.mark.parametrize("preset", PRESETS, ids=lambda p: p.stem)
def test_presets_only_use_registered_controls_and_migrate_without_losing_values(preset, plugins, tmp_path):
    with preset.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == PARAMS_COLUMNS
        rows = list(reader)
    assert rows and all(None not in row and None not in row.values() for row in rows)
    names = [row["Parameter"] for row in rows]
    assert len(names) == len(set(names)), "Duplicate parameters make the effective value ambiguous"
    canonical = {row["Parameter"] for row in DEFAULT_PARAMS}
    plugin_widgets = {plugin.csv_key(w.key): w for plugin in plugins.values() for w in plugin.get_widgets()}
    assert set(names) <= canonical | set(plugin_widgets), "Unknown keys are silently ignored by the pipeline"
    values = {row["Parameter"]: row["Value"] for row in rows}
    for name in filter(None, values.get("plugin_selected", "").split(",")):
        assert name in plugins, "Plugin selections use registered display names"
    for key, widget in plugin_widgets.items():
        if key in values and values[key] and widget.widget_type == "selectbox":
            assert values[key] in widget.options
    for key in ("seg_nuclei_method", "seg_cell_method"):
        if key in values:
            assert values[key] in ("3d_flows", "2d_stitched")
    assert values["input_mode"] in ("Single Path", "CSV File of Paths")
    # Presets cannot know acquisition-specific calibration or channel ordering.
    assert values["voxel_xy_um"] == values["voxel_z_um"] == ""
    copy = tmp_path / preset.name
    shutil.copyfile(preset, copy)
    migrate_params_csv(copy)
    actual = load_params_csv(copy)
    assert {key: actual[key] for key in values} == values
    assert canonical <= actual.keys()


@pytest.mark.parametrize("preset", PRESETS, ids=lambda p: p.stem)
def test_each_registered_recipe_has_complete_navigation_and_linked_preset(preset):
    source = (TRAINING / f"{preset.stem}.md").read_text(encoding="utf-8")
    headings = re.findall(r"^## (.+)$", source, re.MULTILINE)
    for section in SECTIONS:
        assert section in headings
    assert [headings.index(s) for s in SECTIONS] == sorted(headings.index(s) for s in SECTIONS)
    assert f"configs/{preset.name}" in source
    assert f"bfs examples prepare bfs-examples --recipe {preset.stem}" in source
    assert f"bfs examples dry-run bfs-examples --recipe {preset.stem}" in source
    rendered = (TRAINING / f"{preset.stem}.html").read_text(encoding="utf-8")
    assert 'href="catalog.html#run-the-follow-along-examples"' in rendered
    assert (TRAINING / "catalog.html").is_file()
    assert "## CLI alternative\n\n" in source
    assert "- [ ]" in source
    # Verify the source registry and both human-facing catalogs include every recipe.
    for catalog in (
        ROOT / "scripts/build_workflow_html.py",
        ROOT / "README.md",
        TRAINING / "index.md",
        ROOT / "mkdocs.yml",
    ):
        assert preset.stem in catalog.read_text(encoding="utf-8")


def test_recipe_cli_examples_use_actual_command_arguments():
    """Catch obsolete flags such as bfs batch --network-base without running GPU jobs."""
    module = ast.parse((ROOT / "bfs2/cli.py").read_text(encoding="utf-8"))
    signatures = {}
    for node in ast.walk(module):
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, ast.FunctionDef):
                    signatures[(node.name, method.name)] = {arg.arg for arg in method.args.args}
    checked = 0
    for preset in PRESETS:
        source = (TRAINING / f"{preset.stem}.md").read_text(encoding="utf-8")
        # Only the standardized CLI section: detailed historical experiments are
        # retained separately and may include wrappers or external tools.
        section = source.split("## CLI alternative\n", 1)[1].split("\n## ", 1)[0]
        for block in re.findall(r"```bash\n(.*?)```", section, re.DOTALL):
            for line in block.replace("\\\n", " ").splitlines():
                if not line.startswith("bfs "):
                    continue
                argv = shlex.split(line)
                if argv[1] == "tune":
                    key, start = ("TuneCommands", argv[2]), 3
                else:
                    key, start = ("BFS2CLI", argv[1].replace("-", "_")), 2
                allowed = signatures[key]
                for arg in argv[start:]:
                    if arg.startswith("--"):
                        assert arg[2:].split("=", 1)[0].replace("-", "_") in allowed, (preset.stem, arg, key)
                checked += 1
    assert checked >= len(PRESETS)


def test_catalog_feedback_targets_the_catalog_page_not_the_mkdocs_index():
    """The catalog renders from index.md, so its feedback link must be overridden.

    `build_workflow_html.py --check` elides the whole `<section class="feedback">`
    (it tolerates commit-sha drift), so CI cannot catch a regression here.
    """
    catalog = (TRAINING / "catalog.html").read_text(encoding="utf-8")
    assert "workflows/training/catalog.html" in catalog
    assert "%5Bworkflow/catalog%5D" in catalog
    # training/index.html is a different, mkdocs-rendered page; feedback filed
    # from the catalog must not land on it.
    assert "page-url=https%3A//allencell.github.io/biofile-segmentation/latest/workflows/training/index.html" not in catalog
    assert "%5Bworkflow/index%5D" not in catalog

    # The override must not leak into ordinary recipe pages.
    recipe = (TRAINING / "tune-grid-search.html").read_text(encoding="utf-8")
    assert "%5Bworkflow/tune-grid-search%5D" in recipe
    assert "workflows/training/tune-grid-search.html" in recipe

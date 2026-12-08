"""The Segment page skips a file only when every mask its run writes is already on disk.

The page's "Skip if exists" looked at the nuclei mask alone. A file whose nuclei mask was written
and whose cell mask was not (a run stopped between the two, or cells turned on after a nuclei-only
run) was skipped for good, and a pipeline run took the stage for complete. ``bfs batch`` already
required both masks (``_filter_skip_if_exists``); the page now applies the same rule.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import bfs2
from bfs2.segmentation.channel_utils import segmented_masks_present

pytestmark = pytest.mark.unit

NUCLEI = Path("preprocessed/Raw/plate_S0/plate_S0_C1_T0001.tif")
CELL = Path("preprocessed/Raw/plate_S0/plate_S0_C0_T0001.tif")


@pytest.mark.parametrize(
    "existing,cell_input,expected",
    [
        (set(), CELL, (False, False)),
        ({NUCLEI.stem}, CELL, (True, False)),  # the case the page used to skip
        ({CELL.stem}, CELL, (False, True)),
        ({NUCLEI.stem, CELL.stem}, CELL, (True, True)),
        ({NUCLEI.stem}, None, (True, True)),  # no cell input paired: the run writes no cell mask
        (set(), None, (False, True)),
    ],
)
def test_segmented_masks_present_reports_the_nuclei_and_the_cell_mask(existing, cell_input, expected):
    assert segmented_masks_present(NUCLEI, cell_input, existing, {}) == expected


def test_segmented_masks_present_names_a_dual_nuclei_mask_after_the_primary_channel():
    """Dual nuclei mode segments the merged channel and writes the mask under the primary one."""
    from bfs2.config.params_io import resolve_merged_nuclei_channel_index

    params = {
        "nuclei_merge_enabled": "True",
        "nuclei_channel_index": "1",
        "nuclei_channel_index_secondary": "2",
        "channel_count": "3",
    }
    merged = resolve_merged_nuclei_channel_index(params)
    assert merged == 3
    merged_input = Path(f"preprocessed/Raw/plate_S0/plate_S0_C{merged}_T0001.tif")
    assert segmented_masks_present(merged_input, None, {"plate_S0_C1_T0001"}, params) == (True, True)
    assert segmented_masks_present(merged_input, None, {merged_input.stem}, params) == (False, True)


def test_the_page_and_bfs_batch_skip_the_same_files(tmp_path):
    """One rule for both: a (scene, timepoint) ``bfs batch`` drops is a file the page skips."""
    from bfs2.segmentation.orchestrator import _filter_skip_if_exists, _scene_from_path

    scene_in = tmp_path / "in" / "plate_S0"
    scene_in.mkdir(parents=True)
    nuclei = [scene_in / f"plate_S0_C1_T{t:04d}.tif" for t in (1, 2, 3, 4)]
    cells = [scene_in / f"plate_S0_C0_T{t:04d}.tif" for t in (1, 2, 3, 4)]
    for path in nuclei + cells:
        path.touch()
    # The scene folder `bfs batch` writes this scene's masks to (it names it after the scene token).
    scene_out = tmp_path / "out" / (_scene_from_path(nuclei[0]) or scene_in.name)
    scene_out.mkdir(parents=True)
    # T1: both masks. T2: nuclei only. T3: cell only. T4: neither.
    for path in (nuclei[0], cells[0], nuclei[1], cells[2]):
        (scene_out / f"{path.stem}_cp_masks.tif").touch()
    # What the page collects from the scene's output folder before its file loop.
    existing = {f.stem.removesuffix("_cp_masks") for f in scene_out.glob("*_cp_masks.tif*")}

    page_skips = [n for n, c in zip(nuclei, cells, strict=True) if all(segmented_masks_present(n, c, existing, {}))]
    kept_nuclei, kept_cells, keys = _filter_skip_if_exists(nuclei, cells, tmp_path / "out", run_cyto=True, params={})
    assert page_skips == [nuclei[0]]
    assert [n for n in nuclei if n not in kept_nuclei] == page_skips
    assert len(keys) == 1 and len(kept_cells) == 3


def test_the_page_skips_a_file_only_on_both_results_of_the_check():
    """The binding, not a mention: the ``continue`` of the per-file skip stands under both results
    of ``segmented_masks_present(nuclei_input_file, cyto_input_file, ...)``."""
    page = Path(bfs2.__file__).parent / "ui" / "streamlit_app" / "pages" / "segment.py"
    tree = ast.parse(page.read_text(encoding="utf-8"))
    action = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "run_segmentation_action")

    assigns = [
        node
        for node in ast.walk(action)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "segmented_masks_present"
    ]
    assert len(assigns) == 1
    (assign,) = assigns
    assert [ast.unparse(arg) for arg in assign.value.args[:2]] == ["nuclei_input_file", "cyto_input_file"]
    nuclei_done, cell_done = (ast.unparse(target) for target in assign.targets[0].elts)

    skips = [
        node
        for node in ast.walk(action)
        if isinstance(node, ast.If)
        and any(isinstance(s, ast.Continue) for s in node.body)
        and nuclei_done in ast.unparse(node.test)
    ]
    assert len(skips) == 1
    # The nuclei mask is needed only when nuclei are segmented; the cell mask whenever a cell input is paired.
    assert ast.unparse(skips[0].test) == f"({nuclei_done} or not run_nuclei) and {cell_done}"
    # Nothing else in the action decides the skip from the nuclei mask's name alone.
    assert "nuclei_mask_stem(" not in ast.unparse(action)

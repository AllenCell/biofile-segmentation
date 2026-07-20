"""CodeRabbit remediation tests for ``bfs2/segmentation/orchestrator.py`` (PR #447).

Three MAJOR findings pinned here. Running full ``run_segmentation`` /
``run_segmentation_batch`` needs GPU + Cellpose models + real volumes, so the
fixes are verified by AST/source inspection of the exact code blocks plus a
behavioral assertion of the ``cell_*`` parameter-resolution divergence (the same
wiring-test idiom as ``test_wps_seg1_wiring.py`` / ``test_wps_h4_multigpu.py``).

1. H4 ROI-ENABLED cyto preprocessing: the "before ROI crop" cyto branch must use
   ``cell_method`` + ``cell_*`` (from ``seg_cell_method`` / ``seg_cell_*``), NOT the
   nuclei ``seg_method`` + ``stitch_*`` / ``flow_*`` values.
2. ``detect_multi_roi_smart`` must receive ``min_size=roi_min_component_size`` so
   the configured component size (default 5000) is honored, not the function
   default of 100.
3. ``run_segmentation_batch`` must gate ``enable_cellpose_verbose_logging()`` on
   ``seg_verbose_logging`` (empty-safe, default on), matching ``run_segmentation``.
"""

from __future__ import annotations

import ast
import inspect
import textwrap

import pytest

from bfs2.config.params_io import get_param
from bfs2.segmentation import orchestrator
from bfs2.segmentation.orchestrator import (
    run_segmentation,
    run_segmentation_batch,
    select_compartment_preproc_prefix,
)


def _func_source(func) -> str:
    return textwrap.dedent(inspect.getsource(func))


def _find_calls(func, callee_name: str) -> list[ast.Call]:
    """Return all ast.Call nodes whose callee is named ``callee_name``."""
    tree = ast.parse(_func_source(func))
    calls: list[ast.Call] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", None)
            if name == callee_name:
                calls.append(node)
    return calls


# --------------------------------------------------------------------------- #
# Finding 1: ROI-enabled cyto preprocessing follows cell_method / cell_*       #
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_roi_enabled_cyto_preprocess_uses_cell_prefix_not_nuclei():
    """The 'before ROI crop' cyto block must reference cell_* vars, not stitch_*/flow_*.

    This is the ROI-enabled mirror of the already-fixed no-ROI cyto branch. The
    block lives between the cyto ROI percentile log line and the "Cropping
    preprocessed volumes to ROI" log line.
    """
    src = _func_source(run_segmentation)
    # The cyto ROI percentile computation (cyto_roi_pix_*) is unique to the
    # ROI-enabled cyto block and precedes its method-selecting `if`.
    start = src.index("Compute cyto ROI percentiles separately")
    end = src.index("Cropping preprocessed volumes to ROI", start)
    block = src[start:end]

    # The cyto branch selector and enable flag must come from the cell compartment.
    assert "if cell_method ==" in block, "ROI cyto branch must switch on cell_method"
    assert "if cell_preprocess_enable:" in block, "ROI cyto branch must gate on cell_preprocess_enable"

    # Every cell_* preprocessing knob must be wired through.
    for var in (
        "stretch_method=cell_stretch_method",
        "norm3D=cell_norm3d",
        "percentile=(cell_percentile_low, cell_percentile_high)",
        "invert=cell_invert",
        "smooth_radius=cell_smooth_radius",
        "sharpen_radius=cell_sharpen_radius",
        "noise_floor_enable=cell_noise_floor_enable",
        "noise_floor_scale=cell_noise_floor_scale",
        "noise_floor_min=cell_noise_floor_min",
    ):
        assert var in block, f"ROI cyto preprocessing must pass {var}"

    # The nuclei-prefix knobs must NOT leak into the cyto block.
    for leaked in (
        "stretch_method=stitch_stretch_method",
        "stretch_method=flow_stretch_method",
        "norm3D=stitch_norm3d",
        "norm3D=flow_norm3d",
        "invert=stitch_invert",
        "invert=flow_invert",
    ):
        assert leaked not in block, f"ROI cyto block must not reuse nuclei knob {leaked}"

    # Cyto ROI percentile_values are still computed from the cyto channel.
    assert "percentile_values=(cyto_roi_pix_low, cyto_roi_pix_high)" in block


@pytest.mark.unit
def test_cell_method_diverges_from_seg_method_when_configured():
    """cell_method/prefix follow seg_cell_method, independent of nuclei seg_method.

    Confirms the variables the ROI cyto block now reads resolve to the cell
    compartment when seg_cell_method != seg_method (the case the fix targets).
    """
    params = {"seg_method": "2d_stitched", "seg_cell_method": "3d_flows"}
    cell_method, cell_prefix = select_compartment_preproc_prefix(params, "cell")
    assert cell_method == "3d_flows"
    assert cell_prefix == "seg_cell_flow_"

    nuc_method, _ = select_compartment_preproc_prefix(params, "nuclei")
    assert nuc_method == "2d_stitched"
    assert cell_method != nuc_method


@pytest.mark.unit
def test_cell_prefix_falls_back_to_nuclei_at_defaults():
    """When seg_cell_method is unset, cell_method mirrors seg_method (no behavior change)."""
    params = {"seg_method": "2d_stitched"}
    cell_method, _ = select_compartment_preproc_prefix(params, "cell")
    nuc_method, _ = select_compartment_preproc_prefix(params, "nuclei")
    assert cell_method == nuc_method == "2d_stitched"


# --------------------------------------------------------------------------- #
# Finding 2: detect_multi_roi_smart gets min_size=roi_min_component_size       #
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_detect_multi_roi_smart_called_with_configured_min_size():
    """The multi-ROI detect call must forward roi_min_component_size as min_size."""
    calls = _find_calls(run_segmentation, "detect_multi_roi_smart")
    assert calls, "detect_multi_roi_smart call not found in run_segmentation"

    min_size_kwargs = {
        kw.value.id for call in calls for kw in call.keywords if kw.arg == "min_size" and isinstance(kw.value, ast.Name)
    }
    assert "roi_min_component_size" in min_size_kwargs, (
        "detect_multi_roi_smart must be called with min_size=roi_min_component_size "
        f"(found min_size args: {min_size_kwargs or 'none'})"
    )


@pytest.mark.unit
def test_detect_multi_roi_smart_default_min_size_is_too_small():
    """Sanity: the function default (100) is far below the configured 5000.

    Pins WHY the fix matters: without an explicit min_size, tiny specks pass and
    inflate the union ROI.
    """
    sig = inspect.signature(orchestrator.detect_multi_roi_smart)
    assert sig.parameters["min_size"].default == 100


# --------------------------------------------------------------------------- #
# Finding 3: batch verbose logging gated on seg_verbose_logging                #
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_batch_verbose_logging_is_gated():
    """run_segmentation_batch must call enable_cellpose_verbose_logging only when gated.

    The unconditional call is the bug; the fixed call must sit under a guard that
    reads seg_verbose_logging.
    """
    src = _func_source(run_segmentation_batch)
    assert 'get_param(params, "seg_verbose_logging"' in src, "batch must read seg_verbose_logging via get_param"

    tree = ast.parse(src)

    def _enables_verbose(body) -> bool:
        for node in body:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    fn = sub.func
                    name = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", None)
                    if name == "enable_cellpose_verbose_logging":
                        return True
        return False

    # Every enable_cellpose_verbose_logging call must live inside an `if` body
    # (the seg_verbose_logging guard), never at the function's top level.
    guarded_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and _enables_verbose(node.body):
            guarded_count += 1
    assert guarded_count == 1, "the batch verbose call must be inside exactly one if-guard"

    # And it must NOT appear unconditionally in the function's direct statement list.
    fn_def = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    for stmt in fn_def.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            fn = stmt.value.func
            name = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", None)
            assert name != "enable_cellpose_verbose_logging", (
                "batch verbose call must not be an unconditional top-level statement"
            )


@pytest.mark.unit
def test_batch_verbose_default_matches_run_segmentation():
    """The batch guard default (True) matches run_segmentation's empty-safe read."""
    # Empty/missing -> default True (verbose on), preserving prior behavior.
    assert get_param({}, "seg_verbose_logging", True) is True
    assert get_param({"seg_verbose_logging": ""}, "seg_verbose_logging", True) is True
    # Explicit opt-out is honored.
    assert get_param({"seg_verbose_logging": "False"}, "seg_verbose_logging", True) is False

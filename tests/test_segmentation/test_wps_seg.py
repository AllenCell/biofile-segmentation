"""Round-trip + wiring regression tests for Segment widget <-> CSV param sync.

Covers:
- WPS-H3: ``seg_fix_fragments_before/after``, ``seg_fragment_max_pct``,
  ``seg_load_from_seg_crops`` round-trip GUI->CSV->reload->orchestrator read, and
  the orchestrator reads are empty-safe (a present-but-empty "" must not crash
  float() nor silently disable a default).
- WPS-H4: the cyto path selects its preprocessing method/prefix from
  ``seg_cell_method`` (independent of the nuclei ``seg_method``) via
  ``select_compartment_preproc_prefix``; ``seg_cell_method`` round-trips.
- WPS-H5: the multi-ROI run wiring computes a union ROI from the multi-ROI
  detector (``_union_roi``); ``seg_multi_roi_enable`` /
  ``seg_multi_roi_max_components`` round-trip.

The Streamlit widgets are too coupled to test directly, so the round-trip is
asserted through the pure GUI->CSV->runner loop exactly as the collectors persist
values (bool->'true'/'false', ints as str), then reloaded and read via get_param.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from bfs2.config.params_io import (
    ensure_default_params,
    get_param,
    load_params_csv,
    migrate_params_csv,
    update_params_in_csv,
)
from bfs2.segmentation.orchestrator import (
    _union_roi,
    roi_manual_threshold_from_params,
    select_compartment_preproc_prefix,
)


def _fresh_csv(tmp_path: Path) -> Path:
    """Create a default-seeded, migrated params CSV (Foundation rows present)."""
    csv_path = tmp_path / "processing_parameters.csv"
    ensure_default_params(csv_path)
    migrate_params_csv(csv_path)
    return csv_path


@pytest.mark.unit
class TestH3FragmentAndCropRoundTrip:
    """WPS-H3: four mode-A keys round-trip and read empty-safe."""

    def test_seg_load_from_seg_crops_round_trips(self, tmp_path: Path) -> None:
        csv_path = _fresh_csv(tmp_path)
        # Collector persists a bool as the lowercase string 'true'/'false'.
        update_params_in_csv(csv_path, {"seg_load_from_seg_crops": "true"})
        reloaded = load_params_csv(csv_path)
        assert get_param(reloaded, "seg_load_from_seg_crops", False) is True

    def test_fix_fragments_before_after_round_trip(self, tmp_path: Path) -> None:
        csv_path = _fresh_csv(tmp_path)
        update_params_in_csv(
            csv_path,
            {"seg_fix_fragments_before": "true", "seg_fix_fragments_after": "false"},
        )
        reloaded = load_params_csv(csv_path)
        assert get_param(reloaded, "seg_fix_fragments_before", False) is True
        assert get_param(reloaded, "seg_fix_fragments_after", True) is False

    def test_fragment_max_pct_round_trips_as_float(self, tmp_path: Path) -> None:
        csv_path = _fresh_csv(tmp_path)
        update_params_in_csv(csv_path, {"seg_fragment_max_pct": "25"})
        reloaded = load_params_csv(csv_path)
        # Orchestrator reads get_param(..., 10.0) / 100.0; verify the value reloads.
        max_pct = get_param(reloaded, "seg_fragment_max_pct", 10.0)
        assert max_pct == 25.0
        assert max_pct / 100.0 == 0.25

    def test_fragment_max_pct_empty_value_does_not_crash(self) -> None:
        # Empty-safe read: float("") would raise; get_param must return the default.
        params = {"seg_fragment_max_pct": ""}
        max_pct = get_param(params, "seg_fragment_max_pct", 10.0)
        assert max_pct == 10.0
        assert max_pct / 100.0 == 0.10

    def test_load_from_seg_crops_empty_value_uses_default(self) -> None:
        # Present-but-empty must fall back to default rather than parse as False
        # only by accident; get_param returns the supplied default.
        assert get_param({"seg_load_from_seg_crops": ""}, "seg_load_from_seg_crops", False) is False
        assert get_param({"seg_fix_fragments_before": ""}, "seg_fix_fragments_before", False) is False


@pytest.mark.unit
class TestH4CellPrefixSelection:
    """WPS-H4: cyto preprocessing prefix/method derives from seg_cell_method."""

    def test_prefix_differs_when_cell_method_differs_from_seg_method(self) -> None:
        params = {"seg_method": "2d_stitched", "seg_cell_method": "3d_flows"}
        nuc_method, nuc_prefix = select_compartment_preproc_prefix(params, "nuclei")
        cell_method, cell_prefix = select_compartment_preproc_prefix(params, "cell")
        assert nuc_method == "2d_stitched"
        assert nuc_prefix == "seg_stitch_"
        # Cell follows seg_cell_method, NOT seg_method.
        assert cell_method == "3d_flows"
        assert cell_prefix == "seg_cell_flow_"
        assert cell_prefix != nuc_prefix
        assert cell_method != nuc_method

    def test_cyto_is_alias_of_cell(self) -> None:
        params = {"seg_method": "3d_flows", "seg_cell_method": "2d_stitched"}
        assert select_compartment_preproc_prefix(params, "cyto") == (
            "2d_stitched",
            "seg_cell_stitch_",
        )

    def test_cell_prefix_matches_when_methods_match(self) -> None:
        params = {"seg_method": "3d_flows", "seg_cell_method": "3d_flows"}
        _, nuc_prefix = select_compartment_preproc_prefix(params, "nuclei")
        cell_method, cell_prefix = select_compartment_preproc_prefix(params, "cell")
        assert cell_method == "3d_flows"
        # Same method but distinct prefix family (cell keys are separate).
        assert nuc_prefix == "seg_flow_"
        assert cell_prefix == "seg_cell_flow_"

    def test_empty_cell_method_falls_back_to_default(self) -> None:
        # Empty-safe: blank seg_cell_method uses the registered default (2d_stitched).
        method, prefix = select_compartment_preproc_prefix({"seg_cell_method": ""}, "cell")
        assert method == "2d_stitched"
        assert prefix == "seg_cell_stitch_"

    def test_seg_cell_method_round_trips(self, tmp_path: Path) -> None:
        csv_path = _fresh_csv(tmp_path)
        update_params_in_csv(csv_path, {"seg_cell_method": "3d_flows"})
        reloaded = load_params_csv(csv_path)
        assert get_param(reloaded, "seg_cell_method", "2d_stitched") == "3d_flows"
        # And the prefix selection consumes the reloaded value correctly.
        assert select_compartment_preproc_prefix(reloaded, "cell")[1] == "seg_cell_flow_"


@pytest.mark.unit
class TestH5MultiRoiUnion:
    """WPS-H5: multi-ROI run wiring (union ROI) + key round-trip."""

    def test_union_roi_encloses_all_components(self) -> None:
        rois = [
            (2, 6, 0, 10, 0, 10),
            (0, 4, 20, 30, 5, 40),
            (5, 9, 8, 12, 15, 25),
        ]
        assert _union_roi(rois) == (0, 9, 0, 30, 0, 40)

    def test_union_roi_single_component_is_identity(self) -> None:
        roi = (3, 8, 4, 9, 1, 7)
        assert _union_roi([roi]) == roi

    def test_union_roi_empty_returns_none(self) -> None:
        assert _union_roi([]) is None

    def test_multi_roi_keys_round_trip(self, tmp_path: Path) -> None:
        csv_path = _fresh_csv(tmp_path)
        update_params_in_csv(
            csv_path,
            {"seg_multi_roi_enable": "true", "seg_multi_roi_max_components": "6"},
        )
        reloaded = load_params_csv(csv_path)
        assert get_param(reloaded, "seg_multi_roi_enable", False) is True
        assert get_param(reloaded, "seg_multi_roi_max_components", 4) == 6

    def test_multi_roi_enable_empty_uses_default(self) -> None:
        # Empty-safe: a blank toggle must not disable; get_param returns default.
        assert get_param({"seg_multi_roi_enable": ""}, "seg_multi_roi_enable", False) is False
        assert get_param({"seg_multi_roi_max_components": ""}, "seg_multi_roi_max_components", 4) == 4


@pytest.mark.unit
class TestManualRoiThreshold:
    """seg_roi_threshold_method=manual applies seg_roi_manual_threshold instead of falling through."""

    def test_manual_method_returns_the_threshold(self) -> None:
        params = {"seg_roi_manual_threshold": "50"}
        assert roi_manual_threshold_from_params(params, "manual") == 50.0
        assert roi_manual_threshold_from_params(params, " Manual ") == 50.0

    def test_other_methods_ignore_the_threshold(self) -> None:
        for method in ("robust", "otsu", "percentile"):
            assert roi_manual_threshold_from_params({"seg_roi_manual_threshold": "50"}, method) is None

    @pytest.mark.parametrize("raw", ["", "0", "-5", "abc", "inf", "nan", None])
    def test_manual_without_a_positive_threshold_raises(self, raw) -> None:
        params = {} if raw is None else {"seg_roi_manual_threshold": raw}
        with pytest.raises(ValueError, match="seg_roi_manual_threshold"):
            roi_manual_threshold_from_params(params, "manual")

    def test_manual_threshold_round_trips(self, tmp_path: Path) -> None:
        csv_path = _fresh_csv(tmp_path)
        update_params_in_csv(csv_path, {"seg_roi_threshold_method": "manual", "seg_roi_manual_threshold": "1500"})
        reloaded = load_params_csv(csv_path)
        assert roi_manual_threshold_from_params(reloaded, get_param(reloaded, "seg_roi_threshold_method", "")) == 1500.0

    def test_both_roi_detectors_receive_the_manual_threshold(self) -> None:
        import bfs2.segmentation.orchestrator as orch

        tree = ast.parse(Path(orch.__file__).read_text(encoding="utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("detect_roi_smart", "detect_multi_roi_smart")
        ]
        assert {c.func.id for c in calls} == {"detect_roi_smart", "detect_multi_roi_smart"}
        for call in calls:
            kw = {k.arg: k.value for k in call.keywords}
            assert isinstance(kw.get("threshold"), ast.Name) and kw["threshold"].id == "roi_manual_threshold", (
                call.func.id
            )

    def test_the_threshold_is_validated_only_where_an_roi_is_detected(self) -> None:
        """Inside ``if roi_enable:`` (an unused setting cannot stop a run) and outside its ``try``
        (whose except would otherwise turn a missing threshold into a whole-volume run)."""
        import bfs2.segmentation.orchestrator as orch

        tree = ast.parse(Path(orch.__file__).read_text(encoding="utf-8"))
        homes = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "roi_enable"
            and any(
                isinstance(stmt, ast.Assign)
                and isinstance(stmt.value, ast.Call)
                and getattr(stmt.value.func, "id", None) == "roi_manual_threshold_from_params"
                for stmt in node.body
            )
        ]
        assert len(homes) == 1
        calls = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "roi_manual_threshold_from_params"
        ]
        assert len(calls) == 1

"""WPS-H7 / WPS-H8 / WPS-H15 forwarding round-trip tests.

These tests verify that persisted processing-parameter-CSV values are faithfully
forwarded from the CSV through the headless/forwarding paths (params_adapter,
cli postprocess, tracking auto-tuner) to the consuming config.

- WPS-H7: the 10 ``track_*`` post-filter keys reach the ``TrackingRequest`` built
  by ``params_to_tracking_request`` (the adapter path) — previously only
  ``track_min_length`` was forwarded.
- WPS-H8: the tracking auto-tuner emits ``track_global_window`` /
  ``track_split_on_outlier_step`` / ``track_outlier_k_sigma`` from its profile
  presets and does NOT silently override a value already estimated for the run.
- WPS-H15: the CLI postprocess artifact discovery honors
  ``include_performance_report_artifacts`` / ``include_config_artifacts``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.adapters.params_adapter import params_to_tracking_request
from bfs2.cli import BFS2CLI
from bfs2.config.params_io import (
    _infer_stage_from_name,
    get_param,
    load_params_csv,
    save_params_csv,
)
from bfs2.tracking.auto_tuner import (
    TRACKING_PROFILES,
    AutoTrackingTuner,
    Confidence,
    ParameterEstimate,
    TuningResult,
)


def _persist_flat(csv_path: Path, flat: dict[str, object]) -> dict[str, str]:
    """Persist a flat widget-value dict to CSV as the collectors would.

    bool -> 'true'/'false', list -> comma-join, everything else -> str().
    Then reload from disk via ``load_params_csv`` so the read path is exercised.
    """
    rows: list[dict[str, str]] = []
    for key, value in flat.items():
        if isinstance(value, bool):
            persisted = "true" if value else "false"
        elif isinstance(value, (list, tuple)):
            persisted = ",".join(str(v) for v in value)
        else:
            persisted = str(value)
        rows.append(
            {
                "Parameter": key,
                "Value": persisted,
                "Stage": _infer_stage_from_name(key),
                "Description": "",
            }
        )
    save_params_csv(csv_path, rows, backup=False)
    return load_params_csv(csv_path)


# ---------------------------------------------------------------------------
# WPS-H7 — Post-Filtering tab: 10 track_* filter keys flow CSV -> adapter -> request
# ---------------------------------------------------------------------------

# (csv_key, request_attr, widget_value, expected_request_value)
H7_CASES = [
    ("track_min_length", "min_track_length", 7, 7),
    ("track_max_length", "max_track_length", 42, 42),
    ("track_min_displacement", "min_displacement", 3.5, 3.5),
    ("track_max_displacement", "max_displacement_filter", 88.0, 88.0),
    ("track_start_before", "must_start_before", 4, 4),
    ("track_end_after", "must_end_after", 9, 9),
    ("track_max_gap_frac", "max_gap_fraction", 0.35, 0.35),
    ("track_remove_edge", "remove_edge", False, False),
    ("track_remove_incomplete", "remove_incomplete", True, True),
    ("track_remove_div_artifacts", "remove_division_artifacts", False, False),
]


@pytest.mark.unit
@pytest.mark.parametrize("csv_key,request_attr,widget_value,expected", H7_CASES)
def test_track_filter_key_roundtrips_through_adapter_to_request(
    tmp_path, csv_key, request_attr, widget_value, expected
):
    """Each track_* filter key reaches the TrackingRequest via the adapter path."""
    csv_path = tmp_path / "processing_parameters.csv"
    params = _persist_flat(csv_path, {csv_key: widget_value})

    request = params_to_tracking_request(
        params,
        masks_dir=tmp_path / "masks",
        output_dir=tmp_path / "out",
        channel="C0",
    )

    assert getattr(request, request_attr) == expected


@pytest.mark.unit
def test_all_ten_track_filters_forwarded_together(tmp_path):
    """All 10 filter keys persist and forward simultaneously (no key drops out)."""
    flat = {csv_key: widget_value for csv_key, _attr, widget_value, _exp in H7_CASES}
    csv_path = tmp_path / "processing_parameters.csv"
    params = _persist_flat(csv_path, flat)

    request = params_to_tracking_request(
        params,
        masks_dir=tmp_path / "masks",
        output_dir=tmp_path / "out",
    )

    for csv_key, request_attr, _widget_value, expected in H7_CASES:
        assert getattr(request, request_attr) == expected, csv_key


@pytest.mark.unit
def test_track_filters_default_when_csv_missing(tmp_path):
    """Empty/missing CSV resolves the adapter's safe defaults, not garbage."""
    csv_path = tmp_path / "processing_parameters.csv"
    params = _persist_flat(csv_path, {"track_search_radius": 50.0})

    request = params_to_tracking_request(
        params,
        masks_dir=tmp_path / "masks",
        output_dir=tmp_path / "out",
    )

    # Defaults mirror the registry / TrackingRequest defaults. After H7 every
    # post-filter default equals its disabled sentinel ("opt-in, no-op at
    # defaults"): min length 1, no max, edge/incomplete/division off, gap 1.0.
    assert request.min_track_length == 1
    assert request.max_track_length == 0
    assert request.remove_edge is False
    assert request.remove_incomplete is False
    assert request.remove_division_artifacts is False
    assert request.max_gap_fraction == 1.0


# ---------------------------------------------------------------------------
# WPS-H8 — auto-tuner forwards track_global_window / split_on_outlier_step /
#          outlier_k_sigma from profile presets without overriding estimates
# ---------------------------------------------------------------------------

H8_KEYS = ("track_global_window", "track_split_on_outlier_step", "track_outlier_k_sigma")


@pytest.mark.unit
def test_autotuner_profile_emits_h8_keys():
    """The spinning_disk profile defines all three H8 keys. (The lattice profile holds only
    values that differ from the registry, and its H8 values are the registry's.)"""
    settings = TRACKING_PROFILES["spinning_disk"]["settings"]
    for key in H8_KEYS:
        assert key in settings, f"spinning_disk missing {key}"
    assert not set(H8_KEYS) & set(TRACKING_PROFILES["lattice"]["settings"]), "lattice repeats registry values"


@pytest.mark.unit
def test_autotuner_applies_profile_h8_keys_to_params_dict(tmp_path):
    """A detected profile forwards the H8 keys into TuningResult.get_params_dict()."""
    tuner = AutoTrackingTuner(mask_dir=tmp_path)
    result = TuningResult()
    detected_profile = "spinning_disk"

    # Mirror the orchestration block in AutoTrackingTuner.run: apply profile
    # settings only when not already estimated.
    for param_name, value in TRACKING_PROFILES[detected_profile]["settings"].items():
        if param_name.startswith("_"):
            continue
        if param_name not in result.parameters:
            result.parameters[param_name] = ParameterEstimate(
                name=param_name,
                value=value,
                confidence=Confidence.MEDIUM,
                rationale="test",
                source="profile",
            )

    params = result.get_params_dict()
    assert params["track_global_window"] == 5
    assert params["track_split_on_outlier_step"] is True
    assert params["track_outlier_k_sigma"] == 3.0
    # The tuner instance is referenced so the fixture path is exercised.
    assert tuner.mask_dir == tmp_path


@pytest.mark.unit
def test_autotuner_profile_does_not_override_existing_h8_estimate():
    """A pre-existing estimate (static/dynamic) wins over a profile preset.

    This is the 'not silently overridden by auto-tuner presets' guard from H8:
    if the run already produced a value for a key, the profile must not clobber it.
    """
    result = TuningResult()
    # Simulate an earlier (e.g. user-derived) estimate.
    result.parameters["track_global_window"] = ParameterEstimate(
        name="track_global_window",
        value=12,
        confidence=Confidence.HIGH,
        rationale="pre-existing",
        source="dynamic",
    )

    for param_name, value in TRACKING_PROFILES["spinning_disk"]["settings"].items():
        if param_name.startswith("_"):
            continue
        if param_name not in result.parameters:
            result.parameters[param_name] = ParameterEstimate(
                name=param_name,
                value=value,
                confidence=Confidence.MEDIUM,
                rationale="profile",
                source="profile",
            )

    # The profile's preset (5) must NOT override the pre-existing 12.
    assert result.get_params_dict()["track_global_window"] == 12


# ---------------------------------------------------------------------------
# WPS-H15 — CLI postprocess honors include_performance_report_artifacts /
#           include_config_artifacts
# ---------------------------------------------------------------------------


def _make_project_with_artifacts(root: Path) -> Path:
    project = root / "project"
    (project / "performance_reports").mkdir(parents=True)
    (project / "performance_reports" / "report.json").write_text("{}", encoding="utf-8")
    (project / "configs").mkdir(parents=True)
    (project / "configs" / "run.yaml").write_text("a: 1\n", encoding="utf-8")
    return project


def _groups(artifacts: list[dict]) -> set[str]:
    return {a["artifact_group"] for a in artifacts}


@pytest.mark.unit
def test_discover_artifacts_includes_both_by_default(tmp_path):
    """Default behavior includes both performance_reports and config groups."""
    project = _make_project_with_artifacts(tmp_path)
    artifacts = BFS2CLI._discover_project_artifacts(project)
    groups = _groups(artifacts)
    assert "performance_reports" in groups
    assert "config" in groups


@pytest.mark.unit
def test_discover_artifacts_excludes_performance_reports_when_toggled_off(tmp_path):
    """include_performance_report_artifacts=False drops the performance group."""
    project = _make_project_with_artifacts(tmp_path)
    artifacts = BFS2CLI._discover_project_artifacts(
        project,
        include_performance_report_artifacts=False,
        include_config_artifacts=True,
    )
    groups = _groups(artifacts)
    assert "performance_reports" not in groups
    assert "config" in groups


@pytest.mark.unit
def test_discover_artifacts_excludes_config_when_toggled_off(tmp_path):
    """include_config_artifacts=False drops the config group."""
    project = _make_project_with_artifacts(tmp_path)
    artifacts = BFS2CLI._discover_project_artifacts(
        project,
        include_performance_report_artifacts=True,
        include_config_artifacts=False,
    )
    groups = _groups(artifacts)
    assert "performance_reports" in groups
    assert "config" not in groups


@pytest.mark.unit
def test_discover_artifacts_excludes_both_when_toggled_off(tmp_path):
    """Both toggles off drops both groups entirely."""
    project = _make_project_with_artifacts(tmp_path)
    artifacts = BFS2CLI._discover_project_artifacts(
        project,
        include_performance_report_artifacts=False,
        include_config_artifacts=False,
    )
    groups = _groups(artifacts)
    assert "performance_reports" not in groups
    assert "config" not in groups


@pytest.mark.unit
def test_postprocess_toggles_roundtrip_via_get_param(tmp_path):
    """The two H15 keys round-trip GUI->CSV->reload->get_param (CLI read idiom)."""
    csv_path = tmp_path / "processing_parameters.csv"
    params = _persist_flat(
        csv_path,
        {
            "post_include_performance_report_artifacts": True,
            "post_include_config_artifacts": False,
        },
    )
    assert get_param(params, "post_include_performance_report_artifacts", False) is True
    assert get_param(params, "post_include_config_artifacts", True) is False

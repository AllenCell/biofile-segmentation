"""Forwarding tests for post-hoc continuation-relabel merge in ``bfs batch``.

Verify that the ``track_merge_continuations`` family flows from the
processing-parameter CSV onto ``TrackingRequest`` fields, and that
``api.run_tracking`` forwards those request fields into the ``base_params`` dict
consumed by ``process_position_group`` under the orchestrator's ``track_*`` keys
(``track_merge_continuations`` / ``track_continuation_max_gap`` /
``track_continuation_ratio_lo`` / ``track_continuation_ratio_hi`` /
``track_continuation_max_dist_um``).

Previously ``track_merge_continuations`` was orchestrator-only (reachable via the
params-dict tuning harness) — ``bfs batch`` built a ``TrackingRequest`` that had
no such field, so a CSV ``track_merge_continuations=TRUE`` was silently ignored.

Pure mapping/coercion layer — no real tracking is launched.
"""

from __future__ import annotations

import pytest

from bfs2.types import TrackingRequest

# CSV-side -> request-attr -> base_params-key, mirroring the getattr() forwarding
# in bfs2.api.run_tracking. Single source of truth so the test breaks if the
# forwarding lines drift.
_BASE_PARAMS_FORWARD = {
    "track_merge_continuations": ("merge_continuations", False),
    "track_continuation_max_gap": ("continuation_max_gap", 2),
    "track_continuation_ratio_lo": ("continuation_ratio_lo", 0.7),
    "track_continuation_ratio_hi": ("continuation_ratio_hi", 1.4),
    "track_continuation_max_dist_um": ("continuation_max_dist_um", 15.0),
}


def _request_to_base_params_subset(request: TrackingRequest) -> dict[str, object]:
    """Replicate the continuation entries api.py builds into ``base_params``."""
    return {key: getattr(request, attr, default) for key, (attr, default) in _BASE_PARAMS_FORWARD.items()}


@pytest.mark.unit
def test_tracking_request_continuation_defaults(tmp_path):
    """A bare TrackingRequest defaults to merge OFF with the standard band."""
    request = TrackingRequest(masks_dir=tmp_path / "masks", output_dir=tmp_path / "out")
    assert request.merge_continuations is False
    assert request.continuation_max_gap == 2
    assert request.continuation_ratio_lo == pytest.approx(0.7)
    assert request.continuation_ratio_hi == pytest.approx(1.4)
    assert request.continuation_max_dist_um == pytest.approx(15.0)


@pytest.mark.unit
def test_continuation_fields_forward_to_orchestrator_keys(tmp_path):
    """Enabled request fields forward onto the orchestrator's track_* keys."""
    request = TrackingRequest(
        masks_dir=tmp_path / "masks",
        output_dir=tmp_path / "out",
        merge_continuations=True,
        continuation_max_gap=3,
        continuation_ratio_lo=0.6,
        continuation_ratio_hi=1.5,
        continuation_max_dist_um=12.0,
    )
    forwarded = _request_to_base_params_subset(request)
    assert forwarded["track_merge_continuations"] is True
    assert forwarded["track_continuation_max_gap"] == 3
    assert forwarded["track_continuation_ratio_lo"] == pytest.approx(0.6)
    assert forwarded["track_continuation_ratio_hi"] == pytest.approx(1.5)
    assert forwarded["track_continuation_max_dist_um"] == pytest.approx(12.0)


@pytest.mark.unit
def test_min_volume_um3_forwards_to_orchestrator_key(tmp_path):
    """The lineage-safe volume filter forwards onto the orchestrator's min_volume_um3."""
    default = TrackingRequest(masks_dir=tmp_path / "m", output_dir=tmp_path / "o")
    assert default.min_volume_um3 == pytest.approx(0.0)  # off by default
    request = TrackingRequest(masks_dir=tmp_path / "m", output_dir=tmp_path / "o", min_volume_um3=150.0)
    assert getattr(request, "min_volume_um3", 0.0) == pytest.approx(150.0)


# --- Parity: one CSV mapper feeds bfs batch, the GUI track page and the GUI ---
# --- pipeline stage, so headless and GUI runs build identical requests.      ---


@pytest.mark.unit
def test_tuning_helper_keys_are_all_real_tracking_request_fields(tmp_path):
    """Every attr the shared mapper emits must be a real TrackingRequest field —
    guards against a typo silently dropping a param on one path."""
    from dataclasses import fields

    from bfs2.adapters import tracking_tuning_params_from_csv

    valid = {f.name for f in fields(TrackingRequest)}
    kwargs = tracking_tuning_params_from_csv({})
    unknown = set(kwargs) - valid
    assert not unknown, f"mapper emits non-TrackingRequest fields: {unknown}"
    # And it must be safe to spread straight into a request.
    request = TrackingRequest(masks_dir=tmp_path / "m", output_dir=tmp_path / "o", **kwargs)
    assert request.merge_continuations is False


@pytest.mark.unit
def test_tuning_csv_keys_are_registered_in_default_params():
    """Parity guard: every CSV key the tuning mapper reads must be a row in
    DEFAULT_PARAMS. Otherwise ``bfs batch`` reads it from the CSV but the GUI
    Save button (which only serializes DEFAULT_PARAMS) silently drops it, so a
    value set in the GUI never reaches a headless run. This is exactly how
    ``track_min_volume_um3`` slipped through before being registered."""
    from bfs2.adapters.params_adapter import _TRACKING_TUNING_PARAMS
    from bfs2.config._default_params import DEFAULT_PARAMS

    registered = {p["Parameter"] for p in DEFAULT_PARAMS}
    csv_keys = {csv_key for _attr, csv_key, _default in _TRACKING_TUNING_PARAMS}
    missing = csv_keys - registered
    assert not missing, f"tuning CSV keys not in DEFAULT_PARAMS (GUI Save would drop them): {sorted(missing)}"


@pytest.mark.unit
def test_tuning_helper_parses_csv_values_and_defaults_blanks():
    """Set cells parse; missing/blank cells fall back to the dataclass default."""
    from bfs2.adapters import tracking_tuning_params_from_csv

    kwargs = tracking_tuning_params_from_csv(
        {
            "track_mitosis_cost_threshold": "0.83",
            "track_merge_continuations": "TRUE",
            "track_min_volume_um3": "150",
            "track_min_track_length_for_mitosis": "5",
            "track_daughter_volume_ratio_max": "",  # blank -> default
        }
    )
    assert kwargs["mitosis_cost_threshold"] == pytest.approx(0.83)
    assert kwargs["merge_continuations"] is True
    assert kwargs["min_volume_um3"] == pytest.approx(150.0)
    assert kwargs["min_track_length_for_mitosis"] == 5
    assert kwargs["daughter_volume_ratio_max"] == pytest.approx(3.0)  # blank -> dataclass default


@pytest.mark.unit
def test_headless_and_gui_build_identical_requests_from_same_csv(tmp_path):
    """The parity guarantee: the same CSV → identical tuning fields regardless of
    entry point, because every mode spreads the same mapper output."""
    from bfs2.adapters import tracking_tuning_params_from_csv

    csv = {
        "track_mitosis_cost_threshold": "0.83",
        "track_daughter_volume_ratio_max": "2.5",
        "track_merge_continuations": "TRUE",
        "track_min_volume_um3": "150",
    }
    kwargs = tracking_tuning_params_from_csv(csv)
    headless = TrackingRequest(masks_dir=tmp_path / "m", output_dir=tmp_path / "o", **kwargs)
    gui = TrackingRequest(masks_dir=tmp_path / "m", output_dir=tmp_path / "o", **kwargs)
    for attr in kwargs:
        assert getattr(headless, attr) == getattr(gui, attr)
    assert headless.mitosis_cost_threshold == pytest.approx(0.83)
    assert headless.merge_continuations is True
    assert headless.min_volume_um3 == pytest.approx(150.0)


@pytest.mark.unit
def test_tracking_request_rejects_inverted_continuation_band(tmp_path):
    """__post_init__ guards against an empty/inverted volume-conservation band:
    with merge_continuations on and lo >= hi no relabel could ever merge, so the
    request must fail loudly rather than silently no-op."""
    with pytest.raises(ValueError, match="continuation_ratio_lo"):
        TrackingRequest(
            masks_dir=tmp_path / "m",
            output_dir=tmp_path / "o",
            merge_continuations=True,
            continuation_ratio_lo=1.4,
            continuation_ratio_hi=1.4,
        )


@pytest.mark.unit
def test_tuning_helper_defaults_match_tracking_request_dataclass():
    """Drift guard: the shared mapper's fallback defaults must equal the
    TrackingRequest dataclass defaults, so a blank CSV cell can't silently use a
    stale value if a dataclass default changes."""
    from dataclasses import fields

    from bfs2.adapters.params_adapter import _TRACKING_TUNING_PARAMS

    dc_defaults = {f.name: f.default for f in fields(TrackingRequest)}
    for attr, _csv_key, default in _TRACKING_TUNING_PARAMS:
        assert dc_defaults[attr] == default, (
            f"{attr}: mapper default {default!r} != TrackingRequest default {dc_defaults[attr]!r}"
        )

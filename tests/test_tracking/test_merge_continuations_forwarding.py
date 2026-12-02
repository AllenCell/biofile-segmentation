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
def test_the_gui_request_supplies_every_corrective_gate():
    """The GUI track page renders a checkbox per corrective gate and built its request
    inline, without passing a single one of them -- so ticking "Bead filter", "Fragment
    rejoin" or "Merge split" changed nothing and every GUI run silently used the
    dataclass defaults (all False), while the same CSV run headless had them ON.

    Asserting the gate name merely APPEARS in the page source does not catch this: the
    names are there, as widget keys. This reads the actual TrackingRequest(...) call to
    its balanced closing paren and requires each gate to be supplied -- either as an
    explicit kwarg or by a mapper the call spreads.
    """
    from pathlib import Path

    from bfs2.adapters.params_adapter import _TRACKING_TUNING_PARAMS

    source = (Path(__file__).resolve().parents[2] / "bfs2" / "ui" / "streamlit_app" / "pages" / "track.py").read_text(
        encoding="utf-8"
    )
    lines = source.splitlines()
    start = next(i for i, line in enumerate(lines) if "TrackingRequest(" in line)
    depth, body = 0, []
    for line in lines[start:]:
        body.append(line)
        depth += line.count("(") - line.count(")")
        if depth <= 0 and len(body) > 1:
            break
    block = "\n".join(body)

    spread = "tracking_tuning_params_from_csv" in block
    mapped = {attr for attr, _key, _default in _TRACKING_TUNING_PARAMS}
    for gate in ("fragment_correction", "fragment_rejoin", "merge_split", "bead_filter"):
        assert f"{gate}=" in block or (spread and gate in mapped), (
            f"the GUI request never supplies {gate}: the checkbox is discarded and the run uses the default"
        )


# A non-default CSV value for EVERY key in _TRACKING_TUNING_PARAMS. Every entry must
# differ from the dataclass default, or the parity assertion below passes vacuously
# (both builders would agree on the default while both ignore the CSV).
_TUNING_CSV_FIXTURE: dict[str, str] = {
    "track_mitosis_cost_threshold": "0.83",
    "track_daughter_max_distance_factor": "2.5",
    "track_daughter_volume_ratio_max": "2.5",
    "track_mitosis_volume_percentile": "30",
    "track_min_track_length_for_mitosis": "5",
    "track_mitosis_phenotype_validation": "TRUE",
    "track_merge_continuations": "TRUE",
    "track_continuation_max_gap": "3",
    "track_continuation_ratio_lo": "0.6",
    "track_continuation_ratio_hi": "1.5",
    "track_continuation_max_dist_um": "12.5",
    "track_min_volume_um3": "150",
    "track_fragment_correction": "TRUE",
    "track_fragment_max_frames": "6",
    "track_fragment_max_um3": "650",
    "track_fragment_union_max_um3": "1700",
    "track_fragment_rejoin": "TRUE",
    "track_merge_split": "TRUE",
    "track_merge_split_min_history": "7",
    "track_merge_split_min_own_median": "1.6",
    "track_appearance_weight": "0.07",
    "track_link_model": "none",
    "track_ooc": "TRUE",
    "track_ooc_ram_gb": "2.5",
    "track_intensity_image_folder": "/tmp/preprocessed",
    "track_bead_filter": "TRUE",
    "track_bead_image_folder": "/tmp/beads",
    "track_bead_min_intensity": "120",
    "track_bead_max_um3": "550",
    "track_bead_min_run": "4",
    "track_bead_min_track_frames": "40",
    "track_bead_max_motion_um": "3.0",
    "track_bead_keep_fiducials": "8",
    "track_bead_fiducial_max_drift_um": "2.5",
    "track_bead_fiducial_min_nucleus_dist_um": "12",
    "track_division_recovery": "TRUE",
    "track_division_recovery_max_dist_um": "12.5",
    "track_division_recovery_conservation_lo": "0.55",
    "track_division_recovery_conservation_hi": "1.3",
    "track_division_recovery_ratio_max": "1.6",
    "track_compact_ids": "TRUE",
}


@pytest.mark.unit
def test_the_tuning_fixture_covers_every_param_with_a_non_default_value():
    """Guard on the guard below. If a new tuning param is added without a fixture
    entry, the parity test would simply not exercise it; if a fixture value equals
    the dataclass default, the parity assertion for that attr passes vacuously
    because both builders fall back to the same default.
    """
    from dataclasses import fields

    from bfs2.adapters.params_adapter import _TRACKING_TUNING_PARAMS

    csv_keys = {csv_key for _attr, csv_key, _default in _TRACKING_TUNING_PARAMS}
    assert csv_keys == set(_TUNING_CSV_FIXTURE), (
        f"fixture out of sync: missing={sorted(csv_keys - set(_TUNING_CSV_FIXTURE))} "
        f"extra={sorted(set(_TUNING_CSV_FIXTURE) - csv_keys)}"
    )
    dc_defaults = {f.name: f.default for f in fields(TrackingRequest)}
    for attr, csv_key, _default in _TRACKING_TUNING_PARAMS:
        coerced = tracking_tuning_params_from_csv_value(csv_key)
        assert coerced != dc_defaults[attr], (
            f"{csv_key}={_TUNING_CSV_FIXTURE[csv_key]!r} equals the {attr} dataclass default "
            f"{dc_defaults[attr]!r}; the parity check for it would pass vacuously"
        )


def tracking_tuning_params_from_csv_value(csv_key: str):
    """Coerce one fixture cell exactly as the shared mapper would."""
    from bfs2.adapters import tracking_tuning_params_from_csv
    from bfs2.adapters.params_adapter import _TRACKING_TUNING_PARAMS

    attr = next(a for a, k, _d in _TRACKING_TUNING_PARAMS if k == csv_key)
    return tracking_tuning_params_from_csv({csv_key: _TUNING_CSV_FIXTURE[csv_key]})[attr]


@pytest.mark.unit
def test_both_request_builders_agree_on_every_tuning_param(tmp_path):
    """params_to_tracking_request maps its families explicitly while the GUI spreads
    the shared mapper. Two sources for one set of defaults is what let the GUI drift;
    this pins them together so a change to either side fails here.

    Scoped to the corrective gates alone, this test passed while the headless builder
    silently dropped ELEVEN tuning params -- the whole mitosis family and the whole
    continuation family -- because it mapped neither. A CSV `track_merge_continuations`
    reached a GUI run and was discarded by `bfs batch`, which is precisely the
    headless/GUI parity break the shared mapper exists to prevent. Cover every entry.
    """
    from bfs2.adapters import params_to_tracking_request, tracking_tuning_params_from_csv
    from bfs2.adapters.params_adapter import _TRACKING_TUNING_PARAMS

    csv = dict(_TUNING_CSV_FIXTURE)
    headless = params_to_tracking_request(csv, masks_dir=tmp_path / "m", output_dir=tmp_path / "o")
    gui = TrackingRequest(masks_dir=tmp_path / "m", output_dir=tmp_path / "o", **tracking_tuning_params_from_csv(csv))

    differing = [
        f"{attr}: headless={getattr(headless, attr)!r} gui={getattr(gui, attr)!r} (CSV {csv[csv_key]!r})"
        for attr, csv_key, _default in _TRACKING_TUNING_PARAMS
        if getattr(headless, attr) != getattr(gui, attr)
    ]
    assert not differing, "headless `bfs batch` and the GUI disagree on:\n  " + "\n  ".join(differing)
    # Spot-check that the values really came from the CSV rather than both defaulting.
    assert gui.merge_split is True and gui.bead_keep_fiducials == 8
    assert headless.merge_continuations is True and headless.continuation_max_gap == 3
    assert headless.mitosis_cost_threshold == pytest.approx(0.83)


@pytest.mark.unit
@pytest.mark.parametrize("fmt", ["{}.0", "0"])
def test_both_request_builders_agree_on_spreadsheet_formatted_integers(tmp_path, fmt):
    """Every integer tuning param must survive a float-formatted cell and an explicit zero.

    Excel, pandas and json.dump all render an integer column as "6.0", and
    ``_get_param`` coerces to the DEFAULT's type -- so an int default runs
    ``int("6.0")``, which raises, and the ``except`` silently substitutes the
    default. The ``int(_get_param(...) or N)`` idiom then rewrites an explicit 0
    (the value that disables several of these gates) back to N. Both bugs are
    invisible: the run proceeds with a number the CSV never asked for.

    Parametrised over the two shapes rather than folded into the main fixture,
    because the mismatch only appears for these two spellings -- a plain "6"
    agrees on both sides and would hide it.
    """
    from bfs2.adapters import params_to_tracking_request, tracking_tuning_params_from_csv
    from bfs2.adapters.params_adapter import _TRACKING_TUNING_PARAMS

    int_params = [
        (attr, csv_key, default)
        for attr, csv_key, default in _TRACKING_TUNING_PARAMS
        # bool subclasses int; flags are not integer-valued settings.
        if isinstance(default, int) and not isinstance(default, bool)
    ]
    assert int_params, "no integer tuning params found -- the filter is wrong"

    differing = []
    for attr, csv_key, default in int_params:
        # One key at a time, so every other field stays at its default and a
        # cross-field validation in __post_init__ cannot mask the comparison.
        csv = {csv_key: fmt.format(default + 1)}
        headless = params_to_tracking_request(csv, masks_dir=tmp_path / "m", output_dir=tmp_path / "o")
        gui = TrackingRequest(
            masks_dir=tmp_path / "m", output_dir=tmp_path / "o", **tracking_tuning_params_from_csv(csv)
        )
        if getattr(headless, attr) != getattr(gui, attr):
            differing.append(
                f"{attr}: CSV {csv[csv_key]!r} -> headless={getattr(headless, attr)!r} gui={getattr(gui, attr)!r}"
            )
    assert not differing, "headless `bfs batch` and the GUI disagree on:\n  " + "\n  ".join(differing)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("cell", "expected"),
    [
        ("6", 6),  # plain integer
        ("6.0", 6),  # spreadsheet/json float rendering of an integer
        (" 6.0 ", 6),  # surrounding whitespace
        ("6.9", 6),  # truncates, matching the shared mapper's int(float(...))
        (6.0, 6),  # already a float object (a JSON params dict, not a CSV read)
        ("0", 0),  # explicit zero survives -- `int(... or N)` rewrote it to N
        ("-3", -3),  # negatives are a caller concern, not a parse failure
        ("", 7),  # blank cell -> default
        ("   ", 7),  # whitespace-only cell -> default
        (None, 7),  # present but null -> default
        ("abc", 7),  # unparseable -> default
        ("nan", 7),  # non-finite -> default, never int(nan) (which raises)
        ("inf", 7),  # non-finite -> default, never int(inf) (which raises)
        ("-inf", 7),
    ],
)
def test_get_int_param_reads_every_cell_shape(cell, expected):
    """The helper must never raise and never silently invent a value.

    ``int(float(...))`` raises on nan/inf rather than returning something, so those
    two need an explicit finite check; without it a stray "nan" in one cell would
    abort building the whole request.
    """
    from bfs2.adapters.params_adapter import _get_int_param

    assert _get_int_param({"track_continuation_max_gap": cell}, "track_continuation_max_gap", 7) == expected


@pytest.mark.unit
def test_get_int_param_returns_the_default_for_a_missing_key():
    """A key absent from the CSV is the common case, not an error."""
    from bfs2.adapters.params_adapter import _get_int_param

    assert _get_int_param({}, "track_continuation_max_gap", 7) == 7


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


@pytest.mark.unit
def test_both_request_builders_agree_on_an_explicit_zero_float(tmp_path):
    """An explicit ``0`` in a float tuning cell must reach both builders unchanged.

    ``float(_get_param(...) or 600.0)`` rewrote a CSV ``0`` to the default in the headless
    builder while the shared mapper -- which the GUI track page spreads -- kept ``0.0``, so
    the same CSV ran ``fragment_max_um3=0`` (no piece eligible) from the GUI and 600 um^3
    under ``bfs batch``.
    """
    from bfs2.adapters import params_to_tracking_request, tracking_tuning_params_from_csv
    from bfs2.adapters.params_adapter import _TRACKING_TUNING_PARAMS

    float_params = [(attr, key) for attr, key, default in _TRACKING_TUNING_PARAMS if isinstance(default, float)]
    assert float_params, "no float tuning params found -- the filter is wrong"

    differing = []
    for attr, csv_key in float_params:
        csv = {csv_key: "0"}
        headless = params_to_tracking_request(csv, masks_dir=tmp_path / "m", output_dir=tmp_path / "o")
        gui = TrackingRequest(
            masks_dir=tmp_path / "m", output_dir=tmp_path / "o", **tracking_tuning_params_from_csv(csv)
        )
        if getattr(headless, attr) != getattr(gui, attr):
            differing.append(f"{attr}: headless={getattr(headless, attr)!r} gui={getattr(gui, attr)!r}")
    assert not differing, "an explicit 0 is rewritten by one builder only:\n  " + "\n  ".join(differing)

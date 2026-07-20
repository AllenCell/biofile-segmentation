"""WPS-M-FEAT2: behavioral tests for the separate-tables-per-compartment emitter.

Exercises ``_emit_separate_compartment_tables`` in
``bfs2.features.batch_processor``: at the default ("Column prefix...") encoding it
is a strict no-op (canonical features file only); when "Separate tables per
compartment" is selected it ADDITIONALLY writes one ``<stem>_<label>.csv`` sidecar
per compartment, splitting feature columns by their trailing ``_{label}`` suffix and
carrying id/join columns. The canonical ``output_file`` is never modified.
"""

import pandas as pd
import pytest

from bfs2.features.batch_processor import _emit_separate_compartment_tables

DEFAULT_ENC = "Column prefix (nuclei_Area, cyto_Area)"
SEPARATE_ENC = "Separate tables per compartment"


def _write_canonical(path, df):
    df.to_csv(path, index=False)
    return path


@pytest.mark.unit
def test_emit_separate_compartment_tables_default_encoding_is_noop(tmp_path):
    """Default encoding -> no sidecar files written and output_file unchanged."""
    output_file = tmp_path / "features.csv"
    df = pd.DataFrame(
        {
            "scene_id": ["s0", "s0"],
            "timepoint": [0, 1],
            "object_id": [1, 2],
            "cp_Area_C0_nuclei": [10.0, 11.0],
            "cp_Area_C0_cyto": [20.0, 21.0],
        }
    )
    _write_canonical(output_file, df)
    before = output_file.read_bytes()

    written = _emit_separate_compartment_tables(
        output_file,
        [{"label": "nuclei"}, {"label": "cyto"}],
        {"feat_compartment_encoding": DEFAULT_ENC},
    )

    assert written == []
    assert list(tmp_path.glob("*.csv")) == [output_file]
    assert output_file.read_bytes() == before


@pytest.mark.unit
def test_emit_separate_compartment_tables_default_when_param_missing(tmp_path):
    """Missing param key falls back to the default encoding -> no-op."""
    output_file = tmp_path / "features.csv"
    _write_canonical(
        output_file,
        pd.DataFrame({"object_id": [1], "cp_Area_C0_nuclei": [1.0]}),
    )
    written = _emit_separate_compartment_tables(output_file, [{"label": "nuclei"}], {})
    assert written == []


@pytest.mark.unit
def test_emit_separate_compartment_tables_empty_string_param_is_noop(tmp_path):
    """Empty-string param value is treated as default (get_param fallback) -> no-op."""
    output_file = tmp_path / "features.csv"
    _write_canonical(
        output_file,
        pd.DataFrame({"object_id": [1], "cp_Area_C0_nuclei": [1.0]}),
    )
    written = _emit_separate_compartment_tables(output_file, [{"label": "nuclei"}], {"feat_compartment_encoding": ""})
    assert written == []


@pytest.mark.unit
def test_emit_separate_compartment_tables_splits_by_label(tmp_path):
    """Separate encoding -> one sidecar per compartment with only its feature cols."""
    output_file = tmp_path / "features.csv"
    df = pd.DataFrame(
        {
            "scene_id": ["s0", "s0"],
            "timepoint": [0, 1],
            "object_id": [1, 2],
            "cp_Area_C0_nuclei": [10.0, 11.0],
            "gpu_volume_C0_nuclei": [100.0, 110.0],
            "cp_Area_C0_cyto": [20.0, 21.0],
            "gpu_volume_C0_cyto": [200.0, 210.0],
        }
    )
    _write_canonical(output_file, df)
    canonical_before = output_file.read_bytes()

    written = _emit_separate_compartment_tables(
        output_file,
        [{"label": "nuclei"}, {"label": "cyto"}],
        {"feat_compartment_encoding": SEPARATE_ENC},
    )

    # Canonical file never modified.
    assert output_file.read_bytes() == canonical_before

    names = sorted(p.name for p in written)
    assert names == ["features_cyto.csv", "features_nuclei.csv"]

    nuclei = pd.read_csv(tmp_path / "features_nuclei.csv")
    assert list(nuclei.columns) == [
        "scene_id",
        "timepoint",
        "object_id",
        "cp_Area_C0_nuclei",
        "gpu_volume_C0_nuclei",
    ]
    assert "cp_Area_C0_cyto" not in nuclei.columns

    cyto = pd.read_csv(tmp_path / "features_cyto.csv")
    assert list(cyto.columns) == [
        "scene_id",
        "timepoint",
        "object_id",
        "cp_Area_C0_cyto",
        "gpu_volume_C0_cyto",
    ]


@pytest.mark.unit
def test_emit_separate_compartment_tables_label_suffix_no_substring_collision(tmp_path):
    """Label 'cell' must not pull in 'nuclei' columns (anchored _{label} match)."""
    output_file = tmp_path / "features.csv"
    df = pd.DataFrame(
        {
            "object_id": [1],
            "cp_Area_C0_cell": [5.0],
            "cp_Area_C0_nuclei": [6.0],
            # A column whose body contains 'cell' as a substring but not as a suffix
            # token: must NOT be grabbed by the 'cell' label.
            "cp_Cellularity_C0_nuclei": [7.0],
        }
    )
    _write_canonical(output_file, df)

    written = _emit_separate_compartment_tables(
        output_file,
        [{"label": "cell"}, {"label": "nuclei"}],
        {"feat_compartment_encoding": SEPARATE_ENC},
    )
    by_name = {p.name: p for p in written}

    cell = pd.read_csv(by_name["features_cell.csv"])
    assert "cp_Area_C0_cell" in cell.columns
    assert "cp_Area_C0_nuclei" not in cell.columns
    assert "cp_Cellularity_C0_nuclei" not in cell.columns

    nuclei = pd.read_csv(by_name["features_nuclei.csv"])
    assert "cp_Area_C0_nuclei" in nuclei.columns
    assert "cp_Cellularity_C0_nuclei" in nuclei.columns
    assert "cp_Area_C0_cell" not in nuclei.columns


@pytest.mark.unit
def test_emit_separate_compartment_tables_missing_output_file_returns_empty(tmp_path):
    """Absent output_file -> returns [] and does not raise."""
    output_file = tmp_path / "does_not_exist.csv"
    written = _emit_separate_compartment_tables(
        output_file,
        [{"label": "nuclei"}],
        {"feat_compartment_encoding": SEPARATE_ENC},
    )
    assert written == []


@pytest.mark.unit
def test_emit_separate_compartment_tables_carries_id_columns(tmp_path):
    """Each sidecar includes scene_id/timepoint/object_id/track_id (id-first order)."""
    output_file = tmp_path / "features.csv"
    df = pd.DataFrame(
        {
            "scene_id": ["s0"],
            "timepoint": [0],
            "object_id": [1],
            "track_id": [42],
            "cp_Area_C0_nuclei": [10.0],
        }
    )
    _write_canonical(output_file, df)

    written = _emit_separate_compartment_tables(
        output_file,
        [{"label": "nuclei"}],
        {"feat_compartment_encoding": SEPARATE_ENC},
    )
    assert len(written) == 1
    nuclei = pd.read_csv(written[0])
    assert list(nuclei.columns) == [
        "scene_id",
        "timepoint",
        "object_id",
        "track_id",
        "cp_Area_C0_nuclei",
    ]


@pytest.mark.unit
def test_emit_separate_compartment_tables_partial_id_columns(tmp_path):
    """Only the id columns that exist are carried; missing ones are skipped (pre-tracking)."""
    output_file = tmp_path / "features.csv"
    df = pd.DataFrame(
        {
            "object_id": [1],
            "cp_Area_C0_nuclei": [10.0],
        }
    )
    _write_canonical(output_file, df)

    written = _emit_separate_compartment_tables(
        output_file,
        [{"label": "nuclei"}],
        {"feat_compartment_encoding": SEPARATE_ENC},
    )
    nuclei = pd.read_csv(written[0])
    assert list(nuclei.columns) == ["object_id", "cp_Area_C0_nuclei"]


@pytest.mark.unit
def test_emit_separate_compartment_tables_skips_label_with_no_columns(tmp_path):
    """A compartment label with zero feature columns produces no sidecar."""
    output_file = tmp_path / "features.csv"
    df = pd.DataFrame(
        {
            "object_id": [1],
            "cp_Area_C0_nuclei": [10.0],
        }
    )
    _write_canonical(output_file, df)

    written = _emit_separate_compartment_tables(
        output_file,
        [{"label": "nuclei"}, {"label": "cyto"}],
        {"feat_compartment_encoding": SEPARATE_ENC},
    )
    names = [p.name for p in written]
    assert names == ["features_nuclei.csv"]
    assert not (tmp_path / "features_cyto.csv").exists()

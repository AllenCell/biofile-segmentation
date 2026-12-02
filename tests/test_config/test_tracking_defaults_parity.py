"""Every layer that can supply a tracking default agrees with the registry.

A request built with no CSV used to track with half of the lattice profile: the
TrackingRequest dataclass, the params adapter and api.run_tracking's getattr fallbacks
said size_weight 0.5 / dist_weight_in_cost 0.03 / max_jump_factor 1.8 / max_z_step 10 /
min_overlap_fraction 0.05 / output parquet, while the registry -- what every GUI project,
recipe and the CTC benchmark run on -- says 0.3 / 0.10 / 1.5 / 5 / 0.03 / csv. The GUI
widgets disagreed a third way (size_weight 0.0). These tests pin the WHOLE family, derived
from the dataclass and the registry, never a hand-picked subset: a parity test scoped to
part of a family passes while the rest of it drifts.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
from pathlib import Path

import pytest

from bfs2.adapters.params_adapter import params_to_tracking_request
from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.types import TrackingRequest

REPO = Path(__file__).resolve().parents[2]
REGISTRY = {row["Parameter"]: str(row["Value"]) for row in DEFAULT_PARAMS}
DATACLASS = {f.name: f.default for f in dataclasses.fields(TrackingRequest)}
VOXELS = {"voxel_xy_um": "0.2", "voxel_z_um": "0.5"}

#: Fields the adapter fills from something other than a tracking default. Each one is
#: either a path / identity, a value resolved from the run (voxels, devices), or a
#: representation difference ("" vs None) with no tracking meaning.
NOT_DEFAULTS = {
    "analysis_id": "per-run identity",
    "run_id": "per-run identity",
    "masks_dir": "path",
    "output_dir": "path",
    "channel": "adapter passes None for no channel",
    "voxel_xy_um": "from the dataset",
    "voxel_z_um": "from the dataset",
    "anisotropy_ratio": "from the voxels",
    "z_scale": "from the voxels",
    "gpu_devices": "resolved device list",
    "gpu_slots_per_device": "resolved slot count",
    "search_radius_um": "None unless track_physical_units (checked separately below)",
    "phenotype_split_predictions": "adapter passes '' for no file",
}


def _registry_request(tmp_path: Path, **rows: str) -> TrackingRequest:
    return params_to_tracking_request({**REGISTRY, **VOXELS, **rows}, tmp_path / "m", tmp_path / "o")


@pytest.mark.unit
def test_every_tracking_request_default_is_the_registry_value(tmp_path):
    """A request built from a fresh project CSV equals the dataclass defaults, field by field."""
    request = _registry_request(tmp_path)

    drift = {
        name: (getattr(request, name), default)
        for name, default in DATACLASS.items()
        if name not in NOT_DEFAULTS and default is not dataclasses.MISSING and getattr(request, name) != default
    }
    assert drift == {}, f"(registry, dataclass) disagree: {drift}"
    physical = _registry_request(tmp_path, track_physical_units="True")
    assert physical.search_radius_um == DATACLASS["search_radius_um"]


@pytest.mark.unit
def test_a_request_with_no_csv_tracks_like_a_fresh_project(tmp_path):
    """The adapter's fallbacks for a MISSING row are the registry's values too."""
    fresh = _registry_request(tmp_path)
    bare = params_to_tracking_request(dict(VOXELS), tmp_path / "m", tmp_path / "o")

    drift = {
        f.name: (getattr(bare, f.name), getattr(fresh, f.name))
        for f in dataclasses.fields(TrackingRequest)
        if f.name not in ("analysis_id", "run_id") and getattr(bare, f.name) != getattr(fresh, f.name)
    }
    assert drift == {}, f"(missing row, registry row) disagree: {drift}"


def _function(path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)


@pytest.mark.unit
def test_run_tracking_getattr_fallbacks_are_the_dataclass_defaults():
    """Every ``getattr(request, "<field>", <literal>)`` in run_tracking falls back to the default."""
    drift = {}
    for node in ast.walk(_function(REPO / "bfs2" / "api.py", "run_tracking")):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "getattr" and len(node.args) == 3):
            continue
        field, fallback = node.args[1], node.args[2]
        if not (isinstance(field, ast.Constant) and field.value in DATACLASS):
            continue
        try:
            value = ast.literal_eval(fallback)
        except ValueError:
            continue  # computed fallback (e.g. request.max_displacement)
        if field.value == "gpu_slots_per_device":
            continue  # resolved slot count, see NOT_DEFAULTS
        if value != DATACLASS[field.value]:
            drift[field.value] = (value, DATACLASS[field.value])
    assert drift == {}, f"(fallback, dataclass) disagree: {drift}"


def _same(literal, registry_value: str) -> bool:
    if isinstance(literal, bool):
        return str(literal).lower() == registry_value.strip().lower()
    if isinstance(literal, int | float):
        try:
            return float(registry_value) == float(literal)
        except ValueError:
            return False
    if literal is None:
        return registry_value.strip() == ""
    return str(literal).strip().lower() == registry_value.strip().lower()


#: (file, key): why that literal may differ from the registry.
LITERAL_EXCEPTIONS = {
    ("bfs2/ui/streamlit_app/pages/track.py", "track_search_radius"): (
        "a numeric widget cannot hold the registry's 'auto'; state.widget_value_overrides hydrates it"
    ),
    ("bfs2/ui/streamlit_app/pages/track.py", "track_gpu_device"): "device id; the registry's 'auto' is a list sentinel",
    ("bfs2/adapters/params_adapter.py", "track_gpu_device"): "device id; the registry's 'auto' is a list sentinel",
    ("bfs2/adapters/params_adapter.py", "track_gpu_devices"): "parsed list; '' means the single device",
    ("bfs2/adapters/params_adapter.py", "track_compact_ids"): "registry blank = off",
    ("bfs2/tracking/orchestrator.py", "track_compact_ids"): "registry blank = off",
    ("bfs2/tracking/auto_tuner.py", "track_search_radius"): "0 = no radius known to the refinement step",
}

TRACKING_FILES = (
    "bfs2/adapters/params_adapter.py",
    "bfs2/api.py",
    "bfs2/tracking/orchestrator.py",
    "bfs2/tracking/auto_tuner.py",
    "bfs2/ui/streamlit_app/pages/track.py",
)


@pytest.mark.unit
def test_every_literal_tracking_fallback_and_widget_default_is_the_registry_value():
    """Scan each call that names a registered ``track_*`` key with a literal default --
    ``_get_param(params, key, d)``, ``params.get(key, d)``, ``get_param(params, key, d)``,
    ``sm.slider(label, key, default=d)`` -- across every layer that builds or runs a request."""
    drift = []
    for rel in TRACKING_FILES:
        tree = ast.parse((REPO / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            keys = [
                (i, a.value)
                for i, a in enumerate(node.args)
                if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value in REGISTRY
            ]
            if not keys or not keys[0][1].startswith("track_"):
                continue
            i, key = keys[0]
            default_node = next((k.value for k in node.keywords if k.arg == "default"), None)
            if default_node is None and len(node.args) > i + 1:
                default_node = node.args[i + 1]
            if default_node is None:
                continue
            try:
                literal = ast.literal_eval(default_node)
            except ValueError:
                continue
            if (rel, key) in LITERAL_EXCEPTIONS:
                continue
            if not _same(literal, REGISTRY[key]):
                drift.append(f"{rel}:{node.lineno} {key}={literal!r} (registry {REGISTRY[key]!r})")
    assert drift == [], "\n".join(drift)


@pytest.mark.unit
def test_the_rest_tracking_model_defaults_are_the_dataclass_defaults():
    pytest.importorskip("fastapi")
    from bfs2.service.app import TrackingRequestModel

    drift = {
        name: (field.default, DATACLASS[name])
        for name, field in TrackingRequestModel.model_fields.items()
        if name in DATACLASS and name not in NOT_DEFAULTS and field.default != DATACLASS[name]
    }
    assert drift == {}, f"(REST, dataclass) disagree: {drift}"


@pytest.mark.unit
def test_the_track_command_defaults_are_the_dataclass_defaults():
    """``bfs track`` (the console's command) and BFS2CLI.track build requests without a CSV."""
    from bfs2.cli import BFS2CLI
    from bfs2.cli_parity import CSVParityBFS2CLI

    for command in (BFS2CLI.track, CSVParityBFS2CLI.track):
        signature = inspect.signature(command)
        for arg, field in (
            ("search_radius", "search_radius"),
            ("gap_frames", "gap_frames"),
            ("min_track_length", "min_track_length"),
            ("export_geff", "export_geff"),
        ):
            if arg in signature.parameters:
                assert signature.parameters[arg].default == DATACLASS[field], f"{command.__qualname__} {arg}"


#: Registered tracking rows whose value is an integer. A spreadsheet, pandas or json.dump
#: writes such a cell as "3.0"; the GUI's get_param reads it as 3, so the headless adapter
#: must too -- or the lattice profile's track_min_length=3 tracks with 1 under `bfs batch`.
INTEGER_ROWS = sorted(k for k, v in REGISTRY.items() if k.startswith("track_") and v.strip().lstrip("-").isdigit())


@pytest.mark.unit
@pytest.mark.parametrize("key", INTEGER_ROWS)
def test_a_float_formatted_integer_row_reaches_the_request_like_the_integer(tmp_path, key):
    """For every integer row the adapter maps, "N.0" builds the same request as "N"."""
    value = int(REGISTRY[key]) + 2
    as_int = _registry_request(tmp_path, **{key: str(value)})
    if as_int == _registry_request(tmp_path):
        pytest.skip(f"{key} does not reach TrackingRequest")
    as_float = _registry_request(tmp_path, **{key: f"{value}.0"})

    drift = {
        f.name: (getattr(as_float, f.name), getattr(as_int, f.name))
        for f in dataclasses.fields(TrackingRequest)
        if f.name not in ("analysis_id", "run_id") and getattr(as_float, f.name) != getattr(as_int, f.name)
    }
    assert drift == {}, f'{key}="{value}.0" is read differently from "{value}": {drift}'

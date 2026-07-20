"""Unit tests for the json->geff converter helpers (scripts/json_to_geff.py)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "json_to_geff.py"
_spec = importlib.util.spec_from_file_location("json_to_geff", _SCRIPT)
j2g = importlib.util.module_from_spec(_spec)
sys.modules["json_to_geff"] = j2g
assert _spec and _spec.loader
_spec.loader.exec_module(j2g)


def _write_config(path: Path, rows: list[tuple[str, str]]) -> Path:
    """Write a minimal BFS2 ``Parameter,Value,Stage,Description`` CSV."""
    lines = ["Parameter,Value,Stage,Description"]
    lines += [f"{name},{value},metadata,desc" for name, value in rows]
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.mark.unit
class TestReadVoxelFromConfig:
    def test_reads_both_voxel_sizes(self, tmp_path):
        """Both voxel_xy_um and voxel_z_um are parsed as floats."""
        cfg = _write_config(tmp_path / "p.csv", [("voxel_xy_um", "0.145"), ("voxel_z_um", "0.29")])
        assert j2g.read_voxel_from_config(cfg) == (0.145, 0.29)

    def test_missing_keys_return_none(self, tmp_path):
        """Absent voxel parameters yield None rather than raising."""
        cfg = _write_config(tmp_path / "p.csv", [("some_other_param", "1")])
        assert j2g.read_voxel_from_config(cfg) == (None, None)

    def test_blank_value_returns_none(self, tmp_path):
        """A present-but-blank voxel value is treated as missing (None)."""
        cfg = _write_config(tmp_path / "p.csv", [("voxel_xy_um", ""), ("voxel_z_um", "0.3")])
        assert j2g.read_voxel_from_config(cfg) == (None, 0.3)


@pytest.mark.unit
class TestFindTrackingJsons:
    def test_direct_json_file_input(self, tmp_path):
        """A tracking_data.json file path is returned as-is."""
        jf = tmp_path / "tracking_data.json"
        jf.write_text("{}")
        assert j2g.find_tracking_jsons([str(jf)], recursive=False) == [jf]

    def test_directory_finds_sibling_json(self, tmp_path):
        """A directory input resolves to its tracking_data.json child."""
        (tmp_path / "tracking_data.json").write_text("{}")
        assert j2g.find_tracking_jsons([str(tmp_path)], recursive=False) == [tmp_path / "tracking_data.json"]

    def test_directory_without_json_is_skipped(self, tmp_path):
        """A directory lacking tracking_data.json contributes nothing."""
        assert j2g.find_tracking_jsons([str(tmp_path)], recursive=False) == []

    def test_recursive_collects_nested_jsons(self, tmp_path):
        """--recursive walks subdirectories and collects every tracking_data.json."""
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        (tmp_path / "a" / "tracking_data.json").write_text("{}")
        (tmp_path / "b" / "tracking_data.json").write_text("{}")
        result = j2g.find_tracking_jsons([str(tmp_path)], recursive=True)
        assert sorted(result) == sorted([tmp_path / "a" / "tracking_data.json", tmp_path / "b" / "tracking_data.json"])

    def test_nonexistent_path_is_skipped(self, tmp_path):
        """A path that is neither a json file nor a directory is skipped."""
        assert j2g.find_tracking_jsons([str(tmp_path / "missing")], recursive=False) == []

"""seg_memfix: one opt-in token per bounded-memory change, from the run's parameters or BFS_SEG_MEMFIX.

Pure Python (no torch, no Cellpose), so CI runs it: token parsing, implied tokens, precedence of the
environment over the project CSV, the band settings, what manifests record, and that every layer a
CSV value passes through (registry, BFS2Configuration, SegmentationRequest, adapters, CLI/UI builders)
carries the three parameters.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import bfs2
from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.parameter_schema import SegmentationParameters
from bfs2.segmentation import memfix
from bfs2.types import SegmentationRequest

pytestmark = pytest.mark.unit

_PARAMS = ("seg_memfix", "seg_band_ram_gb", "seg_band_dir", "seg_ooc_ram_gb", "seg_ooc_dir")


def test_parse_reads_comma_separated_tokens_case_insensitively():
    assert memfix.parse("") == frozenset()
    assert memfix.parse(None) == frozenset()
    assert memfix.parse(" PCT, lean ,,") == {"pct", "lean"}


def test_parse_adds_the_tokens_a_feature_needs():
    assert memfix.parse("band") == {"band", "lean"}
    assert memfix.parse("block_cuda") == {"block_cuda", "block"}


def test_parse_refuses_an_unknown_token_naming_the_valid_ones():
    with pytest.raises(ValueError, match=r"unknown token\(s\) hygiene.*pct, lean, input"):
        memfix.parse("pct,hygiene")


def test_every_token_is_off_by_default():
    assert memfix.tokens() == frozenset()
    assert not any(memfix.enabled(t) for t in memfix.TOKENS)
    assert memfix.describe()["source"] == "off"


def test_enabled_refuses_a_token_it_does_not_know():
    with pytest.raises(ValueError, match="unknown seg_memfix token"):
        memfix.enabled("blok")


def test_configure_takes_the_runs_parameters():
    memfix.configure({"seg_memfix": "band", "seg_band_ram_gb": "2.5", "seg_band_dir": "ram"})
    assert memfix.enabled("band") and memfix.enabled("lean") and not memfix.enabled("block")
    assert memfix.setting("band_ram_gb") == "2.5" and memfix.setting("band_dir") == "ram"
    assert memfix.describe()["source"] == "seg_memfix"
    memfix.configure({})
    assert memfix.tokens() == frozenset() and memfix.setting("band_dir") == ""


def test_configure_reads_a_blank_pandas_cell_as_empty():
    memfix.configure({"seg_memfix": float("nan"), "seg_band_ram_gb": float("nan"), "seg_band_dir": None})
    assert memfix.tokens() == frozenset() and memfix.setting("band_ram_gb") == ""


def test_configure_validates_before_the_run():
    with pytest.raises(ValueError, match="unknown token"):
        memfix.configure({"seg_memfix": "stream"})
    with pytest.raises(ValueError, match="seg_band_ram_gb"):
        memfix.configure({"seg_band_ram_gb": "-1"})


def test_the_environment_overrides_the_runs_parameters(monkeypatch, caplog):
    monkeypatch.setenv("BFS_SEG_MEMFIX", "block")
    with caplog.at_level("INFO"):
        memfix.configure({"seg_memfix": "pct"})
    assert memfix.tokens() == {"block"}
    assert "overrides seg_memfix='pct'" in caplog.text
    assert memfix.describe()["source"] == "env BFS_SEG_MEMFIX"
    monkeypatch.setenv("BFS_SEG_MEMFIX", "  ")  # blank = not set: the parameter decides
    assert memfix.tokens() == {"pct"}


def test_describe_records_the_allocator_setting_in_force(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    assert memfix.describe()["alloc_conf"] is None  # e.g. "alloc" under WSL2: expandable segments not set
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    assert memfix.describe()["alloc_conf"] == "expandable_segments:True"


def test_band_settings_prefer_the_environment(monkeypatch):
    memfix.configure({"seg_band_ram_gb": "4", "seg_band_dir": "/data/scratch"})
    monkeypatch.setenv("BFS_SEG_BAND_RAM_GB", "1.5")
    assert memfix.setting("band_ram_gb") == "1.5" and memfix.setting("band_dir") == "/data/scratch"
    described = memfix.describe()
    assert described["settings"] == {"band_ram_gb": "1.5", "band_dir": "/data/scratch", "ooc_ram_gb": "", "ooc_dir": ""}
    assert described["env"] == {"BFS_SEG_BAND_RAM_GB": "1.5"}


@pytest.mark.parametrize("value,expected", [("", None), (None, None), ("None", None), ("2", 2.0), (0.5, 0.5)])
def test_parse_ram_gb(value, expected):
    assert memfix.parse_ram_gb(value) == expected


@pytest.mark.parametrize("value", ["0", "-2", "abc", "inf", "nan"])
def test_parse_ram_gb_refuses_what_is_not_a_positive_size(value):
    with pytest.raises(ValueError, match="seg_band_ram_gb"):
        memfix.parse_ram_gb(value)


def test_band_and_block_switches_read_memfix(monkeypatch):
    """The feature modules ask memfix, so a CSV-configured token reaches them (not only the env)."""
    from bfs2.segmentation import band_run3d

    memfix.configure({"seg_memfix": "band,block_cuda"})
    assert band_run3d.requested()
    memfix.configure({"seg_memfix": "block_cuda"})
    assert not band_run3d.requested()
    memfix.configure({"seg_memfix": "band", "seg_band_ram_gb": "3"})
    assert band_run3d.band_ram_budget() == 3 * 2**30


# ---- every layer carries the parameters -------------------------------------------------------------


def test_registry_rows_default_to_off():
    rows = {r["Parameter"]: r for r in DEFAULT_PARAMS}
    for name in _PARAMS:
        assert rows[name]["Value"] == "" and rows[name]["Stage"] == "segment", name
    assert all(token in rows["seg_memfix"]["Description"] for token in memfix.TOKENS)


def test_bfs2_configuration_and_request_default_to_off(tmp_path):
    schema = SegmentationParameters()
    assert (schema.seg_memfix, schema.seg_band_ram_gb, schema.seg_band_dir) == ("", None, "")
    assert (schema.seg_ooc_ram_gb, schema.seg_ooc_dir) == (None, "")
    req = SegmentationRequest(input_path=tmp_path / "in", output_dir=tmp_path / "out")
    assert (req.memfix, req.band_ram_gb, req.band_dir, req.ooc_ram_gb, req.ooc_dir) == ("", None, "", None, "")


def test_request_validates_the_tokens_and_the_budget(tmp_path):
    paths = {"input_path": tmp_path / "in", "output_dir": tmp_path / "out"}
    req = SegmentationRequest(**paths, memfix="band", band_ram_gb="2.5")
    assert req.band_ram_gb == 2.5
    with pytest.raises(ValueError, match="unknown token"):
        SegmentationRequest(**paths, memfix="bnad")
    with pytest.raises(ValueError, match="seg_band_ram_gb"):
        SegmentationRequest(**paths, band_ram_gb=0)
    assert SegmentationRequest(**paths, memfix="ooc", ooc_ram_gb="8").ooc_ram_gb == 8.0
    with pytest.raises(ValueError, match="seg_ooc_ram_gb"):
        SegmentationRequest(**paths, ooc_ram_gb=-1)


def test_params_adapter_carries_the_csv_values(tmp_path):
    from bfs2.adapters.params_adapter import params_to_segmentation_request

    params = {
        "seg_memfix": "pct,band",
        "seg_band_ram_gb": "6",
        "seg_band_dir": str(tmp_path),
        "seg_ooc_ram_gb": "12",
        "seg_ooc_dir": str(tmp_path / "ooc"),
        "cellpose_anisotropy": "1.0",
    }
    req = params_to_segmentation_request(params, tmp_path / "in", tmp_path / "out", "C1")
    assert (req.memfix, req.band_ram_gb, req.band_dir) == ("pct,band", 6.0, str(tmp_path))
    assert (req.ooc_ram_gb, req.ooc_dir) == (12.0, str(tmp_path / "ooc"))


def _segmentation_request_calls(path: Path) -> list[ast.Call]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "SegmentationRequest"
    ]


def test_every_builder_that_reads_the_csv_passes_the_memfix_parameters():
    """A builder that forwards the CSV (extra_params=) but not these fields would send the API an empty
    memfix, which overrides the CSV row: the opt-in would silently do nothing."""
    root = Path(bfs2.__file__).parent
    builders = 0
    for path in root.rglob("*.py"):
        for call in _segmentation_request_calls(path):
            names = {kw.arg for kw in call.keywords}
            if "extra_params" in names:
                builders += 1
                missing = {"memfix", "band_ram_gb", "band_dir", "ooc_ram_gb", "ooc_dir"} - names
                assert not missing, f"{path.relative_to(root)}:{call.lineno} misses {sorted(missing)}"
    assert builders >= 3, "the CLI batch builders and the Streamlit builder forward the CSV"

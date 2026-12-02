"""import_tensorrt refuses NVIDIA's GIL-only bindings on free-threaded Python instead of crashing."""

from __future__ import annotations

import ast
import importlib.util
import sys
import sysconfig
import types
from pathlib import Path

import pytest

from bfs2.utils import trt_import

REPO = Path(__file__).resolve().parents[2]


def _interpreter(monkeypatch, *, free_threaded: bool, nvidia_bindings: bool) -> object:
    fake_trt = types.ModuleType("tensorrt")
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)
    real_var, real_find = sysconfig.get_config_var, importlib.util.find_spec
    monkeypatch.setattr(
        trt_import.sysconfig,
        "get_config_var",
        lambda name: (1 if free_threaded else 0) if name == "Py_GIL_DISABLED" else real_var(name),
    )
    monkeypatch.setattr(
        trt_import.importlib.util,
        "find_spec",
        lambda name, *a: (
            (object() if nvidia_bindings else None) if name == "tensorrt_bindings" else real_find(name, *a)
        ),
    )
    return fake_trt


@pytest.mark.unit
def test_free_threaded_with_nvidia_bindings_raises_import_error_with_the_remedy(monkeypatch):
    _interpreter(monkeypatch, free_threaded=True, nvidia_bindings=True)
    with pytest.raises(ImportError, match="tensorrt-cu13-bindings.*rerun the BFS installer"):
        trt_import.import_tensorrt()


@pytest.mark.unit
@pytest.mark.parametrize(("free_threaded", "nvidia_bindings"), [(True, False), (False, True), (False, False)])
def test_every_other_interpreter_imports_tensorrt(monkeypatch, free_threaded, nvidia_bindings):
    """BFS's cp314t wheel on 3.14t, and NVIDIA's wheel on a GIL interpreter, are both fine."""
    fake = _interpreter(monkeypatch, free_threaded=free_threaded, nvidia_bindings=nvidia_bindings)
    assert trt_import.import_tensorrt() is fake


@pytest.mark.unit
def test_bfs2_imports_tensorrt_only_through_the_guard():
    """A direct import would bypass the check and crash 3.14t on NVIDIA's wheel."""
    direct = []
    for path in (REPO / "bfs2").rglob("*.py"):
        if path.name == "trt_import.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            if any(n == "tensorrt" or n.startswith("tensorrt.") for n in names):
                direct.append(f"{path.relative_to(REPO)}:{node.lineno}")
    assert not direct, f"import tensorrt via bfs2.utils.trt_import.import_tensorrt: {direct}"

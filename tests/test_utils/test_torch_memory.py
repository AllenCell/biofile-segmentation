"""ensure_expandable_segments: add expandable_segments:True where PyTorch reads it, never over a user's choice."""

import logging
import sys
from types import SimpleNamespace

import pytest

from bfs2.utils import torch_memory
from bfs2.utils.torch_memory import (
    EXPANDABLE_SEGMENTS,
    ensure_expandable_segments,
    release_torch_cuda_cache,
    with_expandable_segments,
)


@pytest.fixture
def cuda_not_initialised(monkeypatch):
    """Native Linux / Windows before CUDA starts (this suite also runs under WSL)."""
    monkeypatch.setattr(torch_memory, "_torch_cuda_initialized", lambda: False)
    monkeypatch.setattr(torch_memory, "is_wsl", lambda: False, raising=False)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("conf", "expected"),
    [
        ("", EXPANDABLE_SEGMENTS),
        ("  ", EXPANDABLE_SEGMENTS),
        ("max_split_size_mb:128", "max_split_size_mb:128,expandable_segments:True"),
        ("max_split_size_mb:128,", "max_split_size_mb:128,expandable_segments:True"),
        (
            "garbage_collection_threshold:0.6,roundup_power2_divisions:[256:1,>:4]",
            "garbage_collection_threshold:0.6,roundup_power2_divisions:[256:1,>:4],expandable_segments:True",
        ),
        ("expandable_segments:False", None),  # the user's own choice
        (" expandable_segments : True ", None),
        ("max_split_size_mb:64,expandable_segments:False", None),
        ("backend:cudaMallocAsync", None),  # no expandable segments on the async backend
        ("backend : cudaMallocAsync , max_split_size_mb:64", None),
        ("backend:native", "backend:native,expandable_segments:True"),
    ],
)
def test_with_expandable_segments(conf, expected):
    assert with_expandable_segments(conf) == expected


@pytest.mark.unit
def test_ensure_sets_pytorch_cuda_alloc_conf_when_nothing_is_set(cuda_not_initialised):
    env = {"PATH": "/usr/bin"}
    assert ensure_expandable_segments(env) == "PYTORCH_CUDA_ALLOC_CONF"
    assert env == {"PATH": "/usr/bin", "PYTORCH_CUDA_ALLOC_CONF": EXPANDABLE_SEGMENTS}
    assert ensure_expandable_segments(env) is None  # idempotent
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == EXPANDABLE_SEGMENTS


@pytest.mark.unit
def test_ensure_keeps_the_users_keys_and_value(cuda_not_initialised):
    env = {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128"}
    ensure_expandable_segments(env)
    assert env == {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128,expandable_segments:True"}
    env = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"}
    assert ensure_expandable_segments(env) is None
    assert env == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"}


@pytest.mark.unit
def test_ensure_edits_the_variable_pytorch_reads(cuda_not_initialised):
    """PyTorch reads PYTORCH_CUDA_ALLOC_CONF whenever it is set (even empty), else PYTORCH_ALLOC_CONF."""
    env = {"PYTORCH_ALLOC_CONF": "max_split_size_mb:64"}
    assert ensure_expandable_segments(env) == "PYTORCH_ALLOC_CONF"
    assert env == {"PYTORCH_ALLOC_CONF": "max_split_size_mb:64,expandable_segments:True"}

    env = {"PYTORCH_ALLOC_CONF": "max_split_size_mb:64", "PYTORCH_CUDA_ALLOC_CONF": ""}
    assert ensure_expandable_segments(env) == "PYTORCH_CUDA_ALLOC_CONF"
    assert env == {"PYTORCH_ALLOC_CONF": "max_split_size_mb:64", "PYTORCH_CUDA_ALLOC_CONF": EXPANDABLE_SEGMENTS}

    env = {"PYTORCH_ALLOC_CONF": "backend:cudaMallocAsync"}
    assert ensure_expandable_segments(env) is None
    assert env == {"PYTORCH_ALLOC_CONF": "backend:cudaMallocAsync"}


@pytest.mark.unit
def test_ensure_does_nothing_once_cuda_is_initialised(monkeypatch, caplog):
    monkeypatch.setattr(torch_memory, "_torch_cuda_initialized", lambda: True)
    monkeypatch.setattr(torch_memory, "is_wsl", lambda: False, raising=False)
    monkeypatch.setattr(torch_memory, "_warned_too_late", False)
    env: dict = {}
    with caplog.at_level(logging.INFO, logger="bfs2.utils.torch_memory"):
        assert ensure_expandable_segments(env) is None
        assert ensure_expandable_segments(env) is None
    assert env == {}
    assert sum("already initialised" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.unit
def test_ensure_defaults_to_os_environ(monkeypatch, cuda_not_initialised):
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:32")
    ensure_expandable_segments()
    import os

    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:32,expandable_segments:True"


@pytest.mark.unit
def test_torch_cuda_initialized_never_imports_torch(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert torch_memory._torch_cuda_initialized() is False
    assert "torch" not in sys.modules


@pytest.mark.unit
@pytest.mark.parametrize("initialised", [True, False])
def test_release_torch_cuda_cache_only_after_cuda_init(monkeypatch, initialised):
    calls = []
    fake_cuda = SimpleNamespace(is_initialized=lambda: initialised, empty_cache=lambda: calls.append(1))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_cuda))
    release_torch_cuda_cache()
    assert calls == ([1] if initialised else [])


@pytest.mark.unit
def test_ensure_leaves_the_allocator_alone_under_wsl(monkeypatch, caplog):
    """Expandable segments break CUDA initialisation under WSL2 ('CUDA driver error: unknown error')."""
    monkeypatch.setattr(torch_memory, "_torch_cuda_initialized", lambda: False)
    monkeypatch.setattr(torch_memory, "is_wsl", lambda: True, raising=False)
    monkeypatch.setattr(torch_memory, "_logged_wsl", False, raising=False)
    env: dict[str, str] = {}
    with caplog.at_level("INFO", logger="bfs2.utils.torch_memory"):
        assert torch_memory.ensure_expandable_segments(env) is None
        assert torch_memory.ensure_expandable_segments(env) is None
    assert env == {}
    assert caplog.text.count("break CUDA initialisation under WSL2") == 1, "logged once, with the reason"

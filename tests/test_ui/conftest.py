"""Keep the assistant's workflow memory out of the developer's home folder."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_memory(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("BFS_MEMORY_DIR", str(tmp_path_factory.mktemp("bfs_memory")))

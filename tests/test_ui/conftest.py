"""Keep the assistant's workflow memory out of the developer's home folder."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_memory(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("BFS_MEMORY_DIR", str(tmp_path_factory.mktemp("bfs_memory")))
    # The shipped library is data these tests do not own; each starts with an empty one.
    monkeypatch.setenv("BFS_RECIPE_LIBRARY", str(tmp_path_factory.mktemp("recipe_library")))

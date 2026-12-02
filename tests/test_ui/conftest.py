"""Keep the assistant's workflow memory out of the developer's home folder."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

#: How long a test lets an assistant background job run before calling it hung. The tools return the
#: moment the job finishes, so this only bounds a hang; with the host probes stubbed a job takes ~1 s.
JOB_WAIT_SECONDS = 60

_HOST_PROBES = ("nvidia-smi", "git")


def expanders(node) -> list:
    """The expanders under ``node`` (an AppTest or one of its blocks), in page order.

    Streamlit 1.64's AppTest reports an ``st.expander`` with an ``icon`` as a ``status`` block;
    1.65 reports it as an ``expander``. Accepting both keeps these tests valid on either.
    """
    found = []
    for child in getattr(getattr(node, "_tree", node), "children", {}).values():
        if child.type in ("expander", "status"):
            found.append(child)
        found.extend(expanders(child))
    return found


@pytest.fixture(autouse=True)
def _isolated_memory(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("BFS_MEMORY_DIR", str(tmp_path_factory.mktemp("bfs_memory")))
    # The shipped library is data these tests do not own; each starts with an empty one.
    monkeypatch.setenv("BFS_RECIPE_LIBRARY", str(tmp_path_factory.mktemp("recipe_library")))
    # The key that signs Ask Claude requests lives in the home folder too.
    key = tmp_path_factory.mktemp("bfs2_home") / "viewer_inbox.key"
    monkeypatch.setattr("bfs2.ui.assistant.viewer_inbox.ask_key_path", lambda: key)


@pytest.fixture
def no_host_probes(monkeypatch):
    """Stub the GPU and git probes every run's environment record makes, and fail if anything still
    spawns them.

    ``current_env`` runs ``nvidia-smi`` and ``git rev-parse`` (10 s timeout each) at the start of every
    run, sweep and preprocessing job. What they print depends on the machine, and on a loaded one they
    ate a job's whole wait budget before the fake batch had started.
    """
    from bfs2 import recipes

    monkeypatch.setattr(recipes, "_gpu_name", lambda: "Test GPU")
    monkeypatch.setattr(recipes, "_git_commit", lambda: "0000000")
    spawned: list[list[str]] = []
    real_popen = subprocess.Popen

    def guarded_popen(args, *rest, **kwargs):
        argv = [args] if isinstance(args, (str, bytes)) else list(args)
        if Path(str(argv[0])).stem.lower() in _HOST_PROBES:
            spawned.append([str(a) for a in argv])
        return real_popen(args, *rest, **kwargs)

    # subprocess.run goes through the module's Popen, so this sees both.
    monkeypatch.setattr(subprocess, "Popen", guarded_popen)
    yield
    assert not spawned, f"a test reached the host's {sorted({a[0] for a in spawned})}: {spawned}"

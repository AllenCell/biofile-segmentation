"""Runnable BFS2 workflow tools, shipped with the package.

These are the scripts the numbered ``9_*.bat`` / ``9_*.sh`` wrappers drive. They live inside
``bfs2`` rather than the repo's ``scripts/`` directory so an ``pip install bfs2`` is enough to run
the workflow — no source checkout. Each module keeps its own ``main()``, so::

    python -m bfs2.tools.cnr_report --help

Being a subpackage also keeps the top-level namespace clean: as flat ``scripts/`` modules these
would have installed as importable ``_winpy`` / ``batch_norm`` / ``compare_processing``, which are
collision-prone enough to shadow unrelated projects.

Dev/CI tooling (``sync_deps.py``, ``build_workflow_html.py``, the ``diag_*`` and ``bench_*``
scripts) deliberately stays under the repo's ``scripts/`` — it is referenced by path from CI and is
not something an install needs.
"""

from __future__ import annotations

from pathlib import Path


def wrappers_dir(platform: str) -> Path:
    """Directory holding the packaged ``.bat``/``.sh`` workflow wrappers for ``platform``.

    ``platform`` is ``"windows"`` or ``"linux"``. These ship as package data, so this resolves
    inside the installed package — the installer copies them out to ``<install>/BFS/scripts`` for
    double-clicking, and ``bfs tools-path`` prints this location for a plain pip install.
    """
    return Path(__file__).parent / "wrappers" / platform

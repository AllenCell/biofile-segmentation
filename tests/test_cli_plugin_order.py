"""Guard that plugins runs BEFORE postprocess in the CLI batch pipeline.

The plugin stage was promoted out of postprocessing into its own first-class
step that runs RIGHT BEFORE postprocess. This ordering matters: postprocess's
``discover_plugin_outputs`` pass packages plugin outputs into OME-Zarr and the
project manifest, which only works if the plugin outputs already exist on disk.

This test pins the order at the source-text level so a future refactor can't
silently swap them back.
"""

from __future__ import annotations

import inspect

import pytest


@pytest.mark.unit
def test_plugins_guard_appears_before_postprocess_guard():
    from bfs2.cli import BFS2CLI

    src = inspect.getsource(BFS2CLI)
    plugins_idx = src.find('if "plugins" in stages:')
    postprocess_idx = src.find('if "postprocess" in stages:')

    assert plugins_idx != -1, 'Expected `if "plugins" in stages:` block in BFS2CLI'
    assert postprocess_idx != -1, 'Expected `if "postprocess" in stages:` block in BFS2CLI'
    assert plugins_idx < postprocess_idx, (
        "Plugins guard must appear BEFORE postprocess guard in cli.py — postprocess's "
        "OME-Zarr + manifest pass discovers plugin outputs and only sees them if "
        "plugins already ran."
    )


@pytest.mark.unit
def test_batch_default_stages_unchanged():
    """``bfs batch`` default stages stay opt-in for plugins/postprocess.

    Both are explicitly off by default — users must list them in --stages.
    """
    from bfs2.cli import BFS2CLI

    sig = inspect.signature(BFS2CLI.batch)
    default_stages = sig.parameters["stages"].default
    assert "plugins" not in default_stages.split(",")
    assert "postprocess" not in default_stages.split(",")

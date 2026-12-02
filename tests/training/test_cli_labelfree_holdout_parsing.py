"""``--holdout-stems`` / ``--include-stems`` parse the same however Fire types the value."""

from __future__ import annotations

import pytest

fire = pytest.importorskip("fire")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        # Fire turns this into the tuple ('fovA_t0', 'fovB_t0') before the command sees it.
        ("fovA_t0,fovB_t0", ["fovA_t0", "fovB_t0"]),
        # A hyphen makes Fire keep the whole value as one string.
        ("B2-2_S0,B2_1_S0", ["B2-2_S0", "B2_1_S0"]),
        ("fovA_t0;fovB_t0", ["fovA_t0", "fovB_t0"]),
    ],
)
def test_train_labelfree_holdout_and_include_stems_parse_through_the_console(monkeypatch, tmp_path, typed, expected):
    """Routed through the real ``bfs`` console, both comma forms reach the request as clean stems."""
    from types import SimpleNamespace

    from bfs2 import cli
    from bfs2.cli_entry import BFS2Console

    captured = {}

    def fake_run(request, progress_callback=None):
        captured["request"] = request
        return SimpleNamespace(success=True)

    monkeypatch.setattr(cli, "run_labelfree_training", fake_run)
    monkeypatch.setattr(cli, "_print_result", lambda *a, **k: None)
    ckpt = tmp_path / "init.ckpt"
    ckpt.write_bytes(b"")

    fire.Fire(
        BFS2Console(),
        command=[
            "train_labelfree",
            "--dataset-dirs",
            str(tmp_path),
            "--init",
            str(ckpt),
            "--holdout-stems",
            typed,
            "--include-stems",
            typed,
        ],
    )

    assert captured["request"].holdout_stems == expected
    assert captured["request"].include_stems == expected

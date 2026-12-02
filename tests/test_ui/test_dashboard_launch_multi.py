"""The Data Viewer launcher's multi-project path (P3-10): several roots, a saved workspace, live swaps."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from bfs2.analytics.multi_store import MultiProjectDataStore
from bfs2.analytics.track_data import TrackDataStore
from bfs2.analytics.workspace import ViewerWorkspace, comparison_name, project_entries
from bfs2.ui.dashboard import launch
from bfs2.ui.dashboard.context import DashboardConfig
from bfs2.ui.dashboard.launch import (
    _StoreProxy,
    apply_dashboard_command,
    build_config,
    build_store,
    default_chain,
    parse_args,
    resolve_workspace,
)
from bfs2.visualization import ipc

pytestmark = pytest.mark.unit

BR = "BROffsetCorrected_Crop"
DN = "BROffsetCorrected_AttenuationCorrected_Denoised_Crop"


def _project(root: Path, chains=(BR, DN), offset: float = 10.0) -> Path:
    fdir = root / "features"
    fdir.mkdir(parents=True, exist_ok=True)
    for chain in chains:
        pd.DataFrame(
            {
                "scene_id": ["p_S0", "p_S0", "p_S1"],
                "timepoint": [0, 0, 0],
                "object_id": [1, 2, 1],
                f"gpu_int_mean_C0_nuclei_{chain}": [offset, offset + 1, offset + 2],
            }
        ).to_parquet(fdir / f"{chain}_features.parquet", index=False)
    return root


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    """Workspaces go under tmp_path, never the user's home."""
    ws = tmp_path / "workspaces"
    monkeypatch.setattr("bfs2.analytics.workspace.workspaces_home", lambda: ws)
    return ws


def _args(*extra: str) -> argparse.Namespace:
    return parse_args(["--session-id", "s", *extra])


def test_parse_args_takes_exactly_one_of_root_roots_or_workspace():
    assert _args("--project-root", "A").project_root == "A"
    assert _args("--project-roots", "A", "B", "--chain", BR).project_roots == ["A", "B"]
    assert _args("--workspace", "laser").workspace == "laser"
    for bad in (["--project-root", "A", "--project-roots", "B", "C"], ["--project-root", "A", "--workspace", "w"], []):
        with pytest.raises(SystemExit):
            _args(*bad)


def test_a_single_root_launch_is_unchanged(tmp_path):
    args = _args("--project-root", str(tmp_path))
    assert resolve_workspace(args) is None
    cfg = build_config(args, None)
    assert cfg.project_root == str(tmp_path)
    assert (cfg.project_roots, cfg.workspace, cfg.chain) == ([], "", "")
    # One --project-roots entry is the same single project.
    one = _args("--project-roots", str(tmp_path))
    assert resolve_workspace(one) is None and build_config(one, None).project_root == str(tmp_path)


def test_several_roots_compare_from_a_workspace_folder_outside_every_project(tmp_path, home):
    a, b = _project(tmp_path / "P_3.15"), _project(tmp_path / "P_25")
    args = _args("--project-roots", str(a), str(b), str(a))
    workspace = resolve_workspace(args)
    assert [p.dataset_id for p in workspace.projects] == ["P_3.15", "P_25"]
    assert workspace.chain == BR  # shared by both, non-denoised first
    cfg = build_config(args, workspace)
    assert Path(cfg.project_root) == home / comparison_name([a, b])
    assert cfg.project_roots == [a.as_posix(), b.as_posix()]
    assert cfg.chain == BR and cfg.workspace == ""
    assert not any(Path(cfg.project_root).is_relative_to(r) for r in (a, b))
    # --chain wins.
    assert resolve_workspace(_args("--project-roots", str(a), str(b), "--chain", DN)).chain == DN


def test_a_saved_workspace_launches_by_name(tmp_path, home):
    a, b = _project(tmp_path / "A"), _project(tmp_path / "B", chains=(BR,))
    ViewerWorkspace(name="laser", projects=project_entries([a, b])).save()
    args = _args("--workspace", "laser")
    workspace = resolve_workspace(args)
    cfg = build_config(args, workspace)
    assert cfg.workspace == "laser" and Path(cfg.project_root) == home / "laser"
    assert workspace.chain == BR


def test_default_chain_prefers_a_shared_non_denoised_chain(tmp_path):
    a, b = _project(tmp_path / "A"), _project(tmp_path / "B", chains=(DN,))
    assert default_chain([a, a]) == BR
    assert default_chain([a, b]) == DN
    assert default_chain([a, _project(tmp_path / "C", chains=("Other",))]) is None


def test_build_store_reads_a_comparison_without_writing_into_the_projects(tmp_path, home, monkeypatch):
    cache = tmp_path / "user_cache"
    monkeypatch.setattr("bfs2.analytics.multi_store.viewer_cache_root", lambda: cache)
    a, b = _project(tmp_path / "A"), _project(tmp_path / "B")
    for root in (a, b):  # a CSV table is converted through the per-user cache
        df = pd.read_parquet(root / "features" / f"{BR}_features.parquet")
        (root / "features" / f"{BR}_features.parquet").unlink()
        df.to_csv(root / "features" / f"{BR}_features.csv", index=False)
    before = {p: sorted(x.as_posix() for x in p.rglob("*")) for p in (a, b)}
    args = _args("--project-roots", str(a), str(b))
    workspace = resolve_workspace(args)
    store = build_store(build_config(args, workspace), workspace)
    try:
        assert isinstance(store, MultiProjectDataStore)
        assert store.dataset_row_counts() == {"A": 3, "B": 3}
    finally:
        store.close()
    assert {p: sorted(x.as_posix() for x in p.rglob("*")) for p in (a, b)} == before
    assert any(cache.rglob("*.parquet"))


def test_build_store_opens_one_project_as_before(tmp_path):
    root = _project(tmp_path / "solo")
    store = build_store(DashboardConfig(project_root=str(root)))
    try:
        assert type(store) is TrackDataStore
    finally:
        store.close()


class _Fake:
    def __init__(self, tag):
        self.tag = tag
        self.closed = False

    def close(self):
        self.closed = True


def test_store_proxy_counts_its_swaps():
    proxy = _StoreProxy(_Fake("a"))
    assert proxy.generation == 0
    proxy.swap(_Fake("b"))
    proxy.swap(_Fake("c"))
    assert proxy.generation == 2 and proxy.tag == "c"


def test_a_project_roots_command_swaps_to_a_comparison_and_keeps_the_ipc_folder(tmp_path, home, monkeypatch):
    built: list = []
    monkeypatch.setattr(launch, "build_store", lambda cfg, ws=None: built.append(ws) or _Fake(ws))
    a, b, c = (_project(tmp_path / n) for n in ("A", "B", "C"))
    cfg = DashboardConfig(project_root=str(tmp_path / "ipc_home"), session_id="s")
    proxy = _StoreProxy(_Fake(None))
    seq = ipc.write_dashboard_command(
        cfg.project_root, "s", action="set_sources", project_roots=[str(a), str(b), str(c)], chain=BR
    )
    cmd = ipc.read_command(cfg.project_root, "s", "dashboard")
    assert ipc.should_apply(cmd, seq - 1) and cmd["project_roots"] == [str(a), str(b), str(c)]
    apply_dashboard_command(cfg, proxy, cmd)
    assert proxy.generation == 1 and [p.dataset_id for p in built[0].projects] == ["A", "B", "C"]
    assert cfg.project_root == str(tmp_path / "ipc_home")
    assert cfg.project_roots == [a.as_posix(), b.as_posix(), c.as_posix()] and cfg.chain == BR
    # A plain reload sent to the comparison rebuilds the same comparison.
    apply_dashboard_command(cfg, proxy, {"seq": 2, "action": "reload"})
    assert [p.dataset_id for p in built[1].projects] == ["A", "B", "C"] and built[1].chain == BR
    # Fewer than two projects is refused and leaves everything as it was.
    with pytest.raises(ValueError, match="at least two projects"):
        apply_dashboard_command(cfg, proxy, {"seq": 3, "project_roots": [str(a)]})
    assert proxy.generation == 2


def test_a_new_window_does_not_replay_the_last_command_in_its_folder(tmp_path):
    # The comparison folder outlives its window: a reopened window must not swap to the
    # project set an earlier "Update comparison" sent to the window before it.
    cfg = DashboardConfig(project_root=str(tmp_path / "home"), session_id="s")
    assert launch.applied_command_seq(cfg) == 0
    ipc.write_dashboard_command(cfg.project_root, "s", action="set_sources", project_roots=["A", "B", "C"])
    seq = ipc.write_dashboard_command(cfg.project_root, "s", action="set_sources", project_roots=["A", "B"])
    assert launch.applied_command_seq(cfg) == seq == 2
    cmd = ipc.read_command(cfg.project_root, "s", "dashboard")
    assert not ipc.should_apply(cmd, launch.applied_command_seq(cfg))
    assert launch.applied_command_seq(DashboardConfig(project_root=str(tmp_path / "home"))) == 0


def test_a_single_project_command_swaps_one_store_as_before(tmp_path, monkeypatch):
    root = _project(tmp_path / "solo")
    monkeypatch.setattr(launch, "discover_sources", lambda r: r)
    monkeypatch.setattr(launch, "TrackDataStore", _Fake)
    cfg = DashboardConfig(project_root="old", session_id="s", project_roots=[], mask_dirs=["m"])
    proxy = _StoreProxy(_Fake("x"))
    apply_dashboard_command(cfg, proxy, {"seq": 1, "project_root": str(root), "image_dirs": ["i"]})
    assert proxy.tag == str(root) and cfg.project_root == str(root)
    assert cfg.image_dirs == ["i"] and cfg.mask_dirs == ["m"]


def _classified_project(root: Path, runs: tuple[str, ...]) -> Path:
    """One scene, two objects and one classifier run per ``runs`` (the first is the newest)."""
    (root / "features").mkdir(parents=True)
    rows = pd.DataFrame({"scene_id": ["S0", "S0"], "timepoint": [0, 0], "object_id": [1, 2], "vol": [1.0, 2.0]})
    rows.to_parquet(root / "features" / "features.parquet")
    for n, run in enumerate(runs):
        run_dir = root / "classifier_predictions" / run
        run_dir.mkdir(parents=True)
        out = rows[["scene_id", "timepoint", "object_id"]].assign(predicted_class="A", confidence=0.8)
        out.to_csv(run_dir / "predictions.csv", index=False)
        stamp = 1_700_000_000 + 1000 * (len(runs) - n)
        os.utime(run_dir / "predictions.csv", (stamp, stamp))
    return root


def test_update_data_viewer_keeps_the_classifier_runs_the_rail_picked(tmp_path):
    """Regression (RV-rail-05): a same-project "Update Data Viewer" re-discovered the newest run with
    nothing compared, while the rail's Classifier and Compare pickers kept showing the user's runs."""
    from bfs2.analytics.track_data import discover_sources

    runs = ("rf_20260414_133003", "rf_20260329_215617")  # newest first
    new, old = (f"classifier_predictions/{run}" for run in runs)
    root = _classified_project(tmp_path / "P", runs)
    proxy = _StoreProxy(TrackDataStore(discover_sources(root, predictions_name=old, extra_predictions_names=[new])))
    cfg = DashboardConfig(project_root=str(root), session_id="s")
    try:
        apply_dashboard_command(cfg, proxy, {"seq": 1, "action": "set_sources", "project_root": str(root)})
        assert proxy.generation == 1
        assert proxy.sources.predictions_name == old
        assert [s.name for s in proxy.sources.extra_predictions] == [new]
        # Another project opens on its own newest run, with nothing compared.
        other = _classified_project(tmp_path / "Q", runs)
        apply_dashboard_command(cfg, proxy, {"seq": 2, "action": "set_sources", "project_root": str(other)})
        assert proxy.sources.predictions_name == new and proxy.sources.extra_predictions == ()
    finally:
        proxy.close()


def test_same_root_selection_reads_the_store_only_for_the_same_project(tmp_path):
    sources = SimpleNamespace(predictions_name="run_a", extra_predictions=(SimpleNamespace(name="run_b"),))
    store = SimpleNamespace(sources=sources)
    keep = {"predictions_name": "run_a", "extra_predictions_names": ["run_b"]}
    assert launch.same_root_selection(str(tmp_path), tmp_path.as_posix(), store) == keep
    assert launch.same_root_selection(str(tmp_path), str(tmp_path / "other"), store) == {}
    assert launch.same_root_selection("", str(tmp_path), store) == {}
    # A store without sources (a test double) keeps nothing.
    assert launch.same_root_selection(str(tmp_path), str(tmp_path), _StoreProxy(_Fake("x"))) == {}

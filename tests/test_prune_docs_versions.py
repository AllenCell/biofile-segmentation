"""Tests for the gh-pages docs retention policy (scripts/prune_docs_versions.py)."""

import json
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from prune_docs_versions import KEEP_MINORS, main, versions_to_delete  # noqa: E402

pytestmark = pytest.mark.unit


def _entries(*names, latest=None):
    return [{"version": n, "title": n, "aliases": ["latest"] if n == latest else []} for n in names]


def test_versions_to_delete_collapses_patches_within_a_minor_keeps_highest():
    doomed = versions_to_delete(_entries("2.31.0", "2.31.2", "2.31.1"), keep_minors=8)
    assert doomed == ["2.31.1", "2.31.0"]


def test_versions_to_delete_orders_by_semver_not_string():
    # As strings "2.9.0" > "2.10.0"; a string sort would keep 2.9 and drop 2.10.
    doomed = versions_to_delete(_entries("2.9.0", "2.10.0", "2.8.0"), keep_minors=1)
    assert doomed == ["2.9.0", "2.8.0"]
    # Patch compares numerically too: 2.5.10 beats 2.5.9.
    assert versions_to_delete(_entries("2.5.9", "2.5.10"), keep_minors=1) == ["2.5.9"]


def test_versions_to_delete_never_deletes_dev_or_latest():
    entries = _entries("dev", "2.1.0", "2.2.0", "2.3.0", latest="2.1.0")
    doomed = versions_to_delete(entries, keep_minors=1)
    assert doomed == ["2.2.0"]


def test_versions_to_delete_keeps_latest_even_when_it_is_an_older_patch():
    entries = _entries("2.3.0", "2.3.1", latest="2.3.0")
    assert versions_to_delete(entries, keep_minors=1) == []


def test_versions_to_delete_leaves_unparseable_names_alone():
    entries = _entries("2.1.0", "2.2.0", "v2.0.0", "2.3.0rc1", "nightly", "2.0")
    assert versions_to_delete(entries, keep_minors=1) == ["2.1.0"]


def test_versions_to_delete_respects_keep_minors():
    names = [f"2.{m}.0" for m in range(1, 13)]
    assert versions_to_delete(_entries(*names), keep_minors=3) == [f"2.{m}.0" for m in range(9, 0, -1)]
    assert len(versions_to_delete(_entries(*names))) == len(names) - KEEP_MINORS
    assert versions_to_delete(_entries(*names), keep_minors=20) == []


def test_versions_to_delete_major_version_outranks_minor():
    assert versions_to_delete(_entries("2.34.0", "3.0.0"), keep_minors=1) == ["2.34.0"]


def test_versions_to_delete_rejects_zero_keep_minors():
    with pytest.raises(ValueError, match="keep_minors"):
        versions_to_delete(_entries("2.1.0"), keep_minors=0)


def test_main_dry_run_prints_and_never_calls_mike(tmp_path, monkeypatch, capsys):
    path = tmp_path / "versions.json"
    path.write_text(json.dumps(_entries("dev", "2.1.0", "2.2.0", latest="2.2.0")), encoding="utf-8")

    def _no_mike(*args, **kwargs):
        raise AssertionError(f"dry run ran a command: {args}")

    monkeypatch.setattr("prune_docs_versions.subprocess.run", _no_mike)
    assert main(["--versions-json", str(path), "--keep-minors", "1", "--dry-run"]) == 0
    assert "Would delete 1 docs version(s): 2.1.0" in capsys.readouterr().out


def test_main_deletes_through_mike_with_push(tmp_path, monkeypatch):
    path = tmp_path / "versions.json"
    path.write_text(json.dumps(_entries("2.1.0", "2.2.0", "2.3.0", latest="2.3.0")), encoding="utf-8")
    calls = []
    monkeypatch.setattr("prune_docs_versions.subprocess.run", lambda cmd, **kw: calls.append(cmd))
    assert main(["--versions-json", str(path), "--keep-minors", "1", "--push"]) == 0
    assert calls == [["mike", "delete", "--push", "-m", "Prune 2 old docs versions", "2.2.0", "2.1.0"]]


def test_main_nothing_to_prune_calls_nothing(tmp_path, monkeypatch):
    path = tmp_path / "versions.json"
    path.write_text(json.dumps(_entries("dev", "2.1.0", latest="2.1.0")), encoding="utf-8")
    monkeypatch.setattr("prune_docs_versions.subprocess.run", lambda *a, **k: pytest.fail("ran mike"))
    assert main(["--versions-json", str(path)]) == 0


@pytest.mark.parametrize(
    ("workflow", "job", "deploy_marker"),
    [
        ("docs.yml", "deploy", "mike deploy --push dev"),
        ("release-please.yml", "build-versioned-docs", "mike set-default"),
    ],
)
def test_docs_publishers_prune_after_deploying(workflow, job, deploy_marker):
    doc = yaml.safe_load((REPO / ".github" / "workflows" / workflow).read_text(encoding="utf-8"))
    runs = [step.get("run", "") for step in doc["jobs"][job]["steps"]]
    deploy = next(i for i, r in enumerate(runs) if deploy_marker in r)
    prune = next(i for i, r in enumerate(runs) if "prune_docs_versions.py" in r)
    assert prune > deploy, "prune must run after the deploy so it sees the new version"
    assert "--push" in runs[prune]

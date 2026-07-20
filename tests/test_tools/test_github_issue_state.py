"""Tests for scripts/github_issue_state.py — headless GitHub issue state."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import github_issue_state as gis  # noqa: E402

pytestmark = pytest.mark.unit


# --- pure helpers ---


def test_label_names_dict_and_str_shapes():
    issue = {"labels": [{"name": "dataset"}, {"name": "bfs-done"}, "raw-string-label"]}
    assert gis.label_names(issue) == {"dataset", "bfs-done", "raw-string-label"}


def test_label_names_empty():
    assert gis.label_names({}) == set()
    assert gis.label_names({"labels": None}) == set()


def test_filter_processable_drops_status_labelled():
    issues = [
        {"number": 1, "labels": [{"name": "dataset"}]},
        {"number": 2, "labels": [{"name": "dataset"}, {"name": "bfs-done"}]},
        {"number": 3, "labels": [{"name": "dataset"}, {"name": "bfs-processing"}]},
        {"number": 4, "labels": [{"name": "dataset"}, {"name": "bfs-failed"}]},
    ]
    keep = gis.filter_processable(issues)
    assert [i["number"] for i in keep] == [1]


def test_filter_processable_local_state_dedupe():
    issues = [
        {"number": 1, "title": "3500008771", "labels": [{"name": "dataset"}]},
        {"number": 2, "title": "3500008806", "labels": [{"name": "dataset"}]},
    ]
    keep = gis.filter_processable(
        issues,
        done_barcodes={"3500008771"},
        barcode_of=lambda i: i["title"],
    )
    assert [i["number"] for i in keep] == [2]


def test_filter_processable_barcode_parse_error_keeps_issue():
    issues = [{"number": 5, "labels": [{"name": "dataset"}]}]

    def _boom(_issue):
        raise RuntimeError("no barcode")

    keep = gis.filter_processable(issues, done_barcodes={"x"}, barcode_of=_boom)
    assert [i["number"] for i in keep] == [5]


def test_plan_label_transition_claim():
    add, remove = gis.plan_label_transition({"dataset"}, "claim")
    assert add == ["bfs-processing"]
    assert remove == []


def test_plan_label_transition_done_removes_processing():
    add, remove = gis.plan_label_transition({"dataset", "bfs-processing"}, "done")
    assert add == ["bfs-done"]
    assert remove == ["bfs-processing"]


def test_plan_label_transition_failed_removes_processing_only():
    add, remove = gis.plan_label_transition({"bfs-processing"}, "failed")
    assert add == ["bfs-failed"]
    assert set(remove) == {"bfs-processing"}


def test_plan_label_transition_idempotent_when_already_set():
    add, remove = gis.plan_label_transition({"bfs-done"}, "done")
    assert add == []  # already there
    assert remove == []


def test_plan_label_transition_bad_outcome():
    with pytest.raises(ValueError, match="Unknown outcome"):
        gis.plan_label_transition(set(), "bogus")


# --- thin REST layer with an injected fake session (no network) ---


class _Resp:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else []
        self.text = text

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self, get_responses=None):
        self._get_responses = list(get_responses or [])
        self.calls = []

    def get(self, url, headers=None, params=None, **kwargs):
        self.calls.append(("GET", url, params))
        return self._get_responses.pop(0) if self._get_responses else _Resp(200, [])

    def post(self, url, headers=None, json=None, **kwargs):
        self.calls.append(("POST", url, json))
        return _Resp(200, {})

    def delete(self, url, headers=None, **kwargs):
        self.calls.append(("DELETE", url, None))
        return _Resp(200, {})


def test_list_open_issues_filters_prs_and_paginates(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    # A FULL page (exactly per_page raw items) that INCLUDES a PR. Pagination
    # must key on the raw length, not the PR-filtered length, or page 2 is
    # silently dropped (the bug this guards).
    page1 = _Resp(200, [{"number": 999, "pull_request": {}}] + [{"number": n} for n in range(99)])
    page2 = _Resp(200, [{"number": 1000}])
    sess = _FakeSession([page1, page2])
    issues = gis.list_open_issues("o/r", label="dataset", session=sess, per_page=100)
    numbers = [i["number"] for i in issues]
    assert 999 not in numbers  # PR filtered out
    assert 1000 in numbers  # second page still fetched despite the PR on page 1
    # two GET pages requested
    assert sum(1 for c in sess.calls if c[0] == "GET") == 2


def test_list_issue_comments_paginates(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    page1 = _Resp(200, [{"body": f"c{n}"} for n in range(100)])
    page2 = _Resp(200, [{"body": "last"}])
    sess = _FakeSession([page1, page2])
    bodies = gis.list_issue_comments("o/r", 42, session=sess, per_page=100)
    assert bodies[0] == "c0"
    assert bodies[-1] == "last"
    assert len(bodies) == 101
    assert sum(1 for c in sess.calls if c[0] == "GET") == 2


def test_issue_full_text_appends_comment_bodies(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    # Beads block posted in a LATER comment, not the opening body.
    sess = _FakeSession([_Resp(200, [{"body": "## Beads image\n/allen/beads.nd2"}, {"body": ""}])])
    text = gis.issue_full_text("o/r", {"number": 7, "body": "opening body"}, session=sess)
    assert "opening body" in text
    assert "## Beads image" in text
    assert "/allen/beads.nd2" in text


def test_issue_full_text_no_number_skips_fetch():
    sess = _FakeSession([])
    text = gis.issue_full_text("o/r", {"body": "just body"}, session=sess)
    assert text == "just body"
    assert not sess.calls  # never hit the network without an issue number


def test_apply_labels_add_and_remove(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    sess = _FakeSession()
    gis.apply_labels("o/r", 7, add=["bfs-done"], remove=["bfs-processing"], session=sess)
    posts = [c for c in sess.calls if c[0] == "POST"]
    deletes = [c for c in sess.calls if c[0] == "DELETE"]
    assert posts and posts[0][2] == {"labels": ["bfs-done"]}
    assert deletes and deletes[0][1].endswith("/labels/bfs-processing")


def test_record_outcome_reads_labels_then_transitions(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    issue = _Resp(200, {"number": 7, "labels": [{"name": "dataset"}, {"name": "bfs-processing"}]})
    sess = _FakeSession([issue])
    gis.record_outcome("o/r", 7, "done", comment="run abc -> /out", session=sess)
    posted_labels = [c[2] for c in sess.calls if c[0] == "POST" and "labels" in str(c[1])]
    deleted = [c[1] for c in sess.calls if c[0] == "DELETE"]
    commented = [c for c in sess.calls if c[0] == "POST" and c[1].endswith("/comments")]
    assert {"labels": ["bfs-done"]} in posted_labels
    assert any(u.endswith("/labels/bfs-processing") for u in deleted)
    assert commented and commented[0][2] == {"body": "run abc -> /out"}


def test_missing_token_raises(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="No GitHub token"):
        gis._headers()


def test_raise_for_status_on_error():
    with pytest.raises(RuntimeError, match="GitHub API error 422"):
        gis._raise_for_status(_Resp(422, text="unprocessable"), "do a thing")


def test_load_done_barcodes_shapes(tmp_path):
    dict_state = tmp_path / "a.json"
    dict_state.write_text('{"3500008771": {"run": "x"}, "3500008806": {}}')
    assert gis._load_done_barcodes(str(dict_state)) == {"3500008771", "3500008806"}

    list_state = tmp_path / "b.json"
    list_state.write_text('{"processed": ["3500008771"]}')
    assert gis._load_done_barcodes(str(list_state)) == {"3500008771"}

    assert gis._load_done_barcodes("") == set()
    assert gis._load_done_barcodes(str(tmp_path / "missing.json")) == set()


# --- CLI entrypoint (main) ---


def test_main_list_prints_slim_json(monkeypatch, capsys):
    issue = {"number": 1, "title": "3500008771", "body": "b", "labels": [{"name": "dataset"}]}
    sess = _FakeSession([_Resp(200, [issue])])
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setattr(gis, "_default_session", lambda: sess)

    assert gis.main(["list", "--repo", "o/r", "--label", "dataset"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == [{"number": 1, "title": "3500008771", "body": "b", "labels": ["dataset"]}]


def test_main_list_skip_done_state_file_filters(monkeypatch, capsys, tmp_path):
    # An open dataset issue whose barcode is already recorded locally must be
    # dropped by `list --skip-done --state-file` (the wiring this guards).
    body = "VAST file path: \\\\allen\\aics\\br.czi"
    issues = [
        {"number": 1, "title": "3500008771", "body": body, "labels": [{"name": "dataset"}]},
        {"number": 2, "title": "3500008806", "body": body, "labels": [{"name": "dataset"}]},
    ]
    sess = _FakeSession([_Resp(200, issues)])
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setattr(gis, "_default_session", lambda: sess)
    state = tmp_path / "processed.json"
    state.write_text('{"processed": ["3500008771"]}')

    rc = gis.main(["list", "--repo", "o/r", "--skip-done", "--state-file", str(state)])
    assert rc == 0
    numbers = [i["number"] for i in json.loads(capsys.readouterr().out)]
    assert numbers == [2]


def test_main_record_dispatches_to_record_outcome(monkeypatch, capsys):
    captured = {}

    def _fake_record(repo, number, outcome, *, comment="", **kwargs):
        captured.update(repo=repo, number=number, outcome=outcome, comment=comment)

    monkeypatch.setattr(gis, "record_outcome", _fake_record)
    rc = gis.main(["record", "--repo", "o/r", "--number", "7", "--outcome", "done", "--comment", "ok"])
    assert rc == 0
    assert captured == {"repo": "o/r", "number": 7, "outcome": "done", "comment": "ok"}
    assert "recorded done on o/r#7" in capsys.readouterr().out

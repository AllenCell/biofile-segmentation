"""Tests for the guard that keeps release-please on major version 2.

release-please cut ``chore(main): release 3.0.0`` because PR #718 landed with a
``!`` in its header. These pin both markers the conventional-commits parser reads
as breaking, so the guard cannot regress to letting one through.
"""

import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from check_no_breaking_change_markers import (  # noqa: E402
    check_messages,
    find_breaking_markers,
    iter_commit_messages,
    main,
)

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/no-major-bump.yml"

# The exact header that took the pending release PR to 3.0.0.
PR_718_HEADER = "feat(installer)!: CP3 TensorRT deps + remove dead seg_compile_model knob (#718)"


@pytest.mark.unit
def test_find_breaking_markers_pr_718_header_is_rejected():
    """Test that the real PR #718 header is flagged as breaking."""
    reasons = find_breaking_markers(PR_718_HEADER)
    assert len(reasons) == 1
    assert "`!` breaking marker" in reasons[0]


@pytest.mark.unit
@pytest.mark.parametrize(
    "header",
    [
        "feat!: drop the thing",
        "fix(ui)!: drop the thing",
        "refactor(a-b)!: drop the thing",
    ],
)
def test_find_breaking_markers_bang_headers_are_rejected(header):
    """Test that a `!` before the colon is flagged with or without a scope."""
    assert find_breaking_markers(header)


@pytest.mark.unit
@pytest.mark.parametrize(
    "footer",
    [
        "BREAKING CHANGE: seg_compile_model is removed.",
        "BREAKING-CHANGE: seg_compile_model is removed.",
        "BREAKING CHANGE #123",
    ],
)
def test_find_breaking_markers_footer_tokens_are_rejected(footer):
    """Test that a BREAKING CHANGE token in the body is flagged."""
    message = f"feat(installer): add TRT deps\n\nSome prose.\n\n{footer}\n"
    reasons = find_breaking_markers(message)
    assert len(reasons) == 1
    assert "`BREAKING CHANGE` footer" in reasons[0]


@pytest.mark.unit
@pytest.mark.parametrize(
    "message",
    [
        "feat(installer): CP3 TensorRT deps",
        "fix(ui): pipeline stages read the saved params",
        "chore(main): release 2.32.0",
        # PR #718 used a bare `BREAKING:`, which the parser does NOT read as a
        # footer — only the `!` made it breaking. Keep the guard from over-firing.
        "feat(installer): add TRT deps\n\nBREAKING: seg_compile_model is removed.",
        # A `!` that is not immediately before the colon is not a marker.
        "feat(installer): remove it!\n",
        # Prose mentioning the phrase mid-line is not a footer.
        "fix(ui): tidy\n\nThis is not a BREAKING CHANGE: it is prose.\n",
        "",
    ],
)
def test_find_breaking_markers_clean_messages_are_accepted(message):
    """Test that non-breaking messages produce no violations."""
    assert find_breaking_markers(message) == []


@pytest.mark.unit
def test_check_messages_labels_the_title_and_the_commit_separately():
    """Test that violations name whether they came from the title or a commit."""
    violations = check_messages(
        PR_718_HEADER,
        ["feat(installer): fine\n\nBREAKING CHANGE: removed a knob.\n"],
    )
    assert len(violations) == 2
    assert violations[0].startswith("PR title:")
    assert violations[1].startswith("commit ")


@pytest.mark.unit
def test_check_messages_catches_a_footer_hidden_under_a_clean_title():
    """Test that a squash-merged commit footer is caught despite a clean title."""
    violations = check_messages(
        "feat(installer): CP3 TensorRT deps",
        ["feat(installer): CP3 TensorRT deps\n\nBREAKING CHANGE: knob removed.\n"],
    )
    assert len(violations) == 1
    assert "`BREAKING CHANGE` footer" in violations[0]


@pytest.mark.unit
def test_main_exits_nonzero_on_a_breaking_marker(tmp_path, capsys):
    """Test that the CLI fails and explains the fix when a marker is present."""
    commits = tmp_path / "commits.json"
    commits.write_text(json.dumps([{"commit": {"message": PR_718_HEADER}}]))

    assert main(["--title", PR_718_HEADER, "--commits-json", str(commits)]) == 1
    out = capsys.readouterr().out
    assert "release-please would cut a 3.0.0" in out
    assert "stays on major version 2" in out


@pytest.mark.unit
def test_main_exits_zero_on_clean_commits(tmp_path, capsys):
    """Test that the CLI passes for a PR with no breaking markers."""
    commits = tmp_path / "commits.json"
    commits.write_text(json.dumps([{"commit": {"message": "fix(ui): tidy up"}}]))

    assert main(["--title", "fix(ui): tidy up", "--commits-json", str(commits)]) == 0
    assert "OK" in capsys.readouterr().out


@pytest.mark.unit
def test_main_accepts_a_plain_list_of_message_strings(tmp_path):
    """Test that the checker reads bare message strings as well as API objects."""
    commits = tmp_path / "commits.json"
    commits.write_text(json.dumps([PR_718_HEADER]))

    assert main(["--title", "fix(ui): tidy", "--commits-json", str(commits)]) == 1


@pytest.mark.unit
def test_workflow_runs_on_every_pull_request_with_no_path_filter():
    """Test that the guard cannot be skipped by a path filter."""
    workflow = yaml.safe_load(WORKFLOW.read_text())
    # PyYAML parses the bare `on:` key as the boolean True.
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"pull_request"}
    assert "paths" not in triggers["pull_request"]
    assert "paths-ignore" not in triggers["pull_request"]
    assert "edited" in triggers["pull_request"]["types"], (
        "a PR title edited to add `!` after opening must re-run the guard"
    )


@pytest.mark.unit
def test_workflow_slurps_paginated_commits_into_one_array():
    """Test that the commit fetch stays valid JSON across pages."""
    workflow = yaml.safe_load(WORKFLOW.read_text())
    steps = workflow["jobs"]["no-breaking-markers"]["steps"]
    fetch = next(s["run"] for s in steps if s.get("name") == "Collect the PR's commits")
    assert "--slurp" in fetch, "--paginate without --slurp emits one array per page"


@pytest.mark.unit
def test_iter_commit_messages_reads_the_nested_slurp_shape():
    """Test the real `gh api --paginate --slurp` shape: a list of PAGES.

    --slurp merges the page *responses* into an array, so the payload is a list of
    lists of commit objects, not a flat list. The first CI run of this guard died
    with AttributeError on exactly this.
    """
    payload = [
        [{"commit": {"message": "fix(ui): one"}}, {"commit": {"message": "fix(ui): two"}}],
        [{"commit": {"message": "ci: three"}}],
    ]
    assert iter_commit_messages(payload) == ["fix(ui): one", "fix(ui): two", "ci: three"]


@pytest.mark.unit
def test_iter_commit_messages_reads_the_flat_shape_and_bare_strings():
    """Test that a flat list of commit objects and of strings both still work."""
    assert iter_commit_messages([{"commit": {"message": "ci: a"}}]) == ["ci: a"]
    assert iter_commit_messages(["ci: a", "ci: b"]) == ["ci: a", "ci: b"]


@pytest.mark.unit
def test_main_catches_a_marker_inside_the_nested_slurp_shape(tmp_path, capsys):
    """Test end-to-end that a marker on a later API page is still caught.

    Multiple pages, with the offending commit on the second one: a payload that
    only ever has a single page would not distinguish a flattening bug from a
    lucky read.
    """
    commits = tmp_path / "commits.json"
    commits.write_text(
        json.dumps(
            [
                [{"commit": {"message": "fix(ui): clean"}}, {"commit": {"message": "ci: clean"}}],
                [{"commit": {"message": PR_718_HEADER}}],
            ]
        )
    )

    assert main(["--title", "ci: clean", "--commits-json", str(commits)]) == 1
    assert "`!` breaking marker" in capsys.readouterr().out


@pytest.mark.unit
def test_main_fails_rather_than_passing_vacuously_on_an_empty_read(tmp_path, capsys):
    """Test that an empty commits file fails instead of silently passing."""
    commits = tmp_path / "commits.json"
    commits.write_text("[]")

    assert main(["--title", "ci: clean", "--commits-json", str(commits)]) == 1
    assert "Refusing to pass" in capsys.readouterr().out

"""Notes Claude keeps between sessions, and the "Report a problem" bundle."""

from __future__ import annotations

import json
import zipfile

import pytest

from bfs2.config.params_io import ensure_default_params
from bfs2.ui.assistant import notes as notes_mod
from bfs2.ui.assistant.notes import add_note, list_notes, notes_block, notes_path, remove_note
from bfs2.ui.assistant.report import build_problem_report, transcript_dir
from bfs2.ui.assistant.session import AssistantSession

pytestmark = pytest.mark.unit


@pytest.fixture
def session(tmp_path):
    csv = tmp_path / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    return AssistantSession(tmp_path, csv)


def test_notes_keep_their_scope_newest_first_and_are_not_saved_twice(tmp_path):
    first = add_note(tmp_path, "Crop boxes come from the local file list.", "project", by="claude")
    second = add_note(tmp_path, "Always   preview two scenes.", "all_projects", by="user")
    again = add_note(tmp_path, "crop boxes come from the local file list.", "project", by="claude")
    assert again.note_id == first.note_id, "the same text is returned, not saved twice"
    assert second.text == "Always preview two scenes.", "whitespace is normalised"
    notes = list_notes(tmp_path)
    assert {n.scope for n in notes} == {"project", "all_projects"}
    assert notes_path(tmp_path, "project").parent == tmp_path / ".bfs_assistant"
    assert notes_path(tmp_path, "all_projects").parent != tmp_path / ".bfs_assistant"


def test_note_text_is_checked(tmp_path):
    with pytest.raises(ValueError, match="needs text"):
        add_note(tmp_path, "   ", "project", by="user")
    with pytest.raises(ValueError, match="at most 500"):
        add_note(tmp_path, "x" * 501, "project", by="user")
    with pytest.raises(ValueError, match="scope"):
        add_note(tmp_path, "ok", "everywhere", by="user")  # type: ignore[arg-type]


def test_remove_note_finds_it_in_either_scope(tmp_path):
    keep = add_note(tmp_path, "Keep me.", "project", by="user")
    drop = add_note(tmp_path, "Drop me.", "all_projects", by="user")
    assert remove_note(tmp_path, drop.note_id).text == "Drop me."
    assert [n.note_id for n in list_notes(tmp_path)] == [keep.note_id]
    with pytest.raises(ValueError, match="No note"):
        remove_note(tmp_path, drop.note_id)


def test_a_hand_edited_line_that_no_longer_parses_is_skipped(tmp_path):
    good = add_note(tmp_path, "Still read.", "project", by="user")
    with open(notes_path(tmp_path, "project"), "a", encoding="utf-8") as handle:
        handle.write("not json\n" + json.dumps({"text": "no id"}) + "\n")
    assert [n.note_id for n in list_notes(tmp_path)] == [good.note_id]


def test_notes_block_lists_ids_and_leaves_out_what_does_not_fit(tmp_path, monkeypatch):
    assert "none yet" in notes_block(tmp_path)
    for i in range(3):
        add_note(tmp_path, f"Note number {i} about this project.", "project", by="claude")
    block = notes_block(tmp_path)
    assert "follow them" in block and block.count("\n- [") == 3 and ", project]" in block
    monkeypatch.setattr(notes_mod, "MAX_PROMPT_CHARS", 60)
    assert "older notes left out" in notes_block(tmp_path)


def test_every_message_to_claude_carries_the_notes(session):
    from bfs2.ui.assistant.router import build_prompt

    add_note(session.project_root, "The user works on lattice data.", "all_projects", by="user")
    prompt = build_prompt({"text": "hello"}, session)
    assert "The user works on lattice data." in prompt
    assert prompt.index("Notes from earlier sessions") < prompt.index("The user wrote:")


def test_the_problem_report_bundles_state_logs_notes_and_transcripts(session, tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude_home"))
    session.submit_request("preview both scenes", model=None, effort=None)  # writes state.json
    add_note(session.project_root, "A note.", "project", by="claude")
    logs = session.project_root / "logs"
    logs.mkdir()
    (logs / "bfs2_1.jsonl").write_text("{}\n", encoding="utf-8")
    transcripts = transcript_dir(session.state_dir / "cli")
    transcripts.mkdir(parents=True)
    (transcripts / "abc.jsonl").write_text('{"type": "assistant"}\n', encoding="utf-8")

    path = build_problem_report(session, "Claude said it cannot click Load Preview.")
    assert path.parent == session.state_dir / "reports"
    with zipfile.ZipFile(path) as bundle:
        names = set(bundle.namelist())
        readme = bundle.read("README.txt").decode()
    assert {
        "README.txt",
        "assistant/state.json",
        "params/processing_parameters.csv",
        "notes/project.jsonl",
        "logs/bfs2_1.jsonl",
        "claude_transcripts/abc.jsonl",
    } <= names
    assert "Claude said it cannot click Load Preview." in readme
    assert "assistant/changes.jsonl" in readme, "files it could not find are named, not silently dropped"


def test_transcript_dir_matches_claude_codes_folder_naming(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "home"))
    folder = transcript_dir(tmp_path / "Project_X" / ".bfs_assistant" / "cli")
    assert folder.parent == tmp_path / "home" / "projects"
    assert folder.name.endswith("-Project-X--bfs-assistant-cli")

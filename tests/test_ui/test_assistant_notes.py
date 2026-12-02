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


# ---------------------------------------------------------------------- memory that holds up
def test_notes_block_spells_the_scope_as_bfs_remember_takes_it(tmp_path):
    """Listed as "all projects", the scope was copied back with the space and bfs_remember refused it (live run)."""
    add_note(tmp_path, "Nuclei are in channel 1.", "all_projects", by="claude")
    block = notes_block(tmp_path)
    assert ", all_projects] Nuclei are in channel 1." in block and "all projects]" not in block


def test_deleting_a_note_appends_a_tombstone_instead_of_rewriting_the_file(tmp_path):
    """A rewrite drops whatever another workstation appended in between; an append cannot."""
    keep = add_note(tmp_path, "Keep me.", "all_projects", by="user")
    drop = add_note(tmp_path, "Drop me.", "all_projects", by="user")
    path = notes_path(tmp_path, "all_projects")
    before = path.read_text(encoding="utf-8")
    remove_note(tmp_path, drop.note_id)
    after = path.read_text(encoding="utf-8")
    assert after.startswith(before), "the file is only appended to"
    assert [n.note_id for n in list_notes(tmp_path)] == [keep.note_id]
    with pytest.raises(ValueError, match="No note"):
        remove_note(tmp_path, drop.note_id)


def test_a_torn_last_line_does_not_swallow_the_next_note(tmp_path):
    """A write cut short (a crash, a sync conflict) leaves no newline; the next note must stay readable."""
    path = notes_path(tmp_path, "project")
    path.parent.mkdir(parents=True)
    path.write_text('{"note_id": "torn", "text": "half', encoding="utf-8")
    saved = add_note(tmp_path, "Still readable.", "project", by="claude")
    assert [n.note_id for n in list_notes(tmp_path)] == [saved.note_id]


def test_the_same_text_from_two_workstations_is_listed_once(tmp_path):
    path = notes_path(tmp_path, "all_projects")
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"note_id": "aaaa1111", "text": "Use the lattice crop.", "created": "2026-10-01T09:00:00", "by": "claude"},
        {"note_id": "bbbb2222", "text": "use the lattice crop.", "created": "2026-10-01T09:00:01", "by": "claude"},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert [n.note_id for n in list_notes(tmp_path)] == ["aaaa1111"]


def test_forgetting_a_note_saved_on_two_workstations_deletes_both_copies(tmp_path):
    """The reader shows one of two same-text notes; Forget on it must not bring the hidden twin back."""
    path = notes_path(tmp_path, "all_projects")
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"note_id": "aaaa1111", "text": "Use the lattice crop.", "created": "2026-10-01T09:00:00", "by": "claude"},
        {"note_id": "bbbb2222", "text": "use the lattice crop.", "created": "2026-10-01T09:00:01", "by": "claude"},
        {"note_id": "cccc3333", "text": "Keep this one.", "created": "2026-10-01T09:00:02", "by": "user"},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    remove_note(tmp_path, "aaaa1111")
    assert [n.note_id for n in list_notes(tmp_path)] == ["cccc3333"]


_WRITER = """
import sys, time
from pathlib import Path
from bfs2.ui.assistant.notes import add_note, remove_note
root, who, count, gate = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
(gate / f"ready_{who}").touch()
while not (gate / "go").exists():  # start together, so the writes overlap
    time.sleep(0.001)
for i in range(count):
    note = add_note(root, f"{who} note {i}", "all_projects", by=who)
    if who == "churn":
        remove_note(root, note.note_id)
"""


def test_two_workstations_writing_one_shared_memory_lose_no_notes(tmp_path, monkeypatch):
    """BFS_MEMORY_DIR on a shared folder: one writer adds notes while another adds and deletes its own."""
    import subprocess
    import sys
    import time
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    memory = tmp_path / "shared_memory"
    monkeypatch.setenv("BFS_MEMORY_DIR", str(memory))
    gate = tmp_path / "gate"
    gate.mkdir()
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _WRITER, str(tmp_path / f"project_{who}"), who, "300", str(gate)], cwd=repo
        )
        for who in ("keeper", "churn")
    ]
    deadline = time.monotonic() + 120
    while len(list(gate.glob("ready_*"))) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    (gate / "go").touch()
    assert [p.wait(timeout=240) for p in procs] == [0, 0]
    texts = {n.text for n in list_notes(tmp_path)}
    assert texts == {f"keeper note {i}" for i in range(300)}, "every note the other writer added survives"


def test_merge_notes_skips_what_is_present_or_deleted_and_keeps_ids(tmp_path):
    from bfs2.ui.assistant.notes import Note, merge_notes, read_notes

    here = add_note(tmp_path, "Already here.", "project", by="user")
    gone = add_note(tmp_path, "Deleted here.", "project", by="user")
    remove_note(tmp_path, gone.note_id)
    path = notes_path(tmp_path, "project")
    incoming = [
        Note("x1", "already HERE.", "all_projects", "2026-01-01T00:00:00", "claude"),
        Note(gone.note_id, "Deleted here.", "all_projects", "2026-01-01T00:00:00", "claude"),
        Note("fresh001", "New from the old workstation.", "all_projects", "2026-01-02T00:00:00", "claude"),
        Note(here.note_id, "Another note whose id is taken.", "all_projects", "2026-01-03T00:00:00", "user"),
        Note("long", "x" * 501, "all_projects", "2026-01-03T00:00:00", "user"),
    ]
    added, skipped = merge_notes(path, "project", incoming)
    assert [n.note_id for n in skipped] == ["x1", gone.note_id, "long"]
    assert added[0].note_id == "fresh001" and added[0].created == "2026-01-02T00:00:00"
    assert added[1].note_id != here.note_id and added[1].by == "user"
    assert {n.text for n in read_notes(path, "project")} == {
        "Already here.",
        "New from the old workstation.",
        "Another note whose id is taken.",
    }
    assert merge_notes(path, "project", incoming) == ([], incoming), "merging twice adds nothing"


def test_note_changes_lists_what_a_reply_saved_and_removed(tmp_path):
    from bfs2.ui.assistant.notes import note_changes

    old = add_note(tmp_path, "Old.", "project", by="claude")
    before = list_notes(tmp_path)
    new = add_note(tmp_path, "New.", "all_projects", by="claude")
    remove_note(tmp_path, old.note_id)
    assert note_changes(before, list_notes(tmp_path)) == {
        "saved": [{"note_id": new.note_id, "scope": "all_projects", "text": "New."}],
        "removed": [{"note_id": old.note_id, "scope": "project", "text": "Old."}],
    }


def test_prompt_order_keeps_the_users_notes_first_then_the_newest(tmp_path, monkeypatch):
    from bfs2.ui.assistant.notes import Note, prompt_order

    notes = [
        Note("c1", "Claude, old.", "project", "2026-01-01T00:00:00", "claude"),
        Note("c2", "Claude, new.", "project", "2026-03-01T00:00:00", "claude"),
        Note("u1", "User, oldest.", "all_projects", "2025-01-01T00:00:00", "user"),
    ]
    assert [n.note_id for n in prompt_order(notes)] == ["u1", "c2", "c1"]
    for note in notes:
        path = notes_path(tmp_path, note.scope)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(
                json.dumps({"note_id": note.note_id, "text": note.text, "created": note.created, "by": note.by}) + "\n"
            )
    monkeypatch.setattr(notes_mod, "MAX_PROMPT_CHARS", 70)
    block = notes_block(tmp_path)
    assert "User, oldest." in block and "Claude, new." in block and "Claude, old." not in block


# ---------------------------------------------------------------------- learning from the conversation
def test_asked_question_finds_the_questions_a_reply_put_to_the_user():
    from bfs2.ui.assistant.notes import asked_question

    # The live replies: a question first, then a sentence; a numbered list of questions.
    assert asked_question("What microscope did you use? Tell me the objective too.\n\nI won't change anything.") == (
        "What microscope did you use?"
    )
    listed = "Please tell me:\n\n1. **Which microscope did you use?** (the model)\n2. **Where are your images?** Give the path."
    assert asked_question(listed) == "Which microscope did you use? Where are your images?"
    assert asked_question("Done. See https://example.org/a?b=c and `x?` for details.") is None
    assert asked_question("") is None


def test_is_correction_reads_how_a_message_opens():
    from bfs2.ui.assistant.notes import is_correction

    for text in ("No, channel 2.", "Actually it is 0.2 um.", "That's wrong", "I meant the other file", "Wrong scene"):
        assert is_correction(text), text
    for text in ("Nothing else to add.", "Notably, it worked.", "Yes, run it.", ""):
        assert not is_correction(text), text


def _answered(session, text, answer, conversation="sess-1"):
    request = session.submit_request(text, model=None, effort=None)
    session.claim_next_request()
    session.answer_request(request["id"], answer, summary={"session_id": conversation})
    return request


def test_an_answer_to_claudes_question_asks_it_to_save_the_resolution(session):
    from bfs2.ui.assistant.notes import learning_nudge

    _answered(session, "Set the voxel size.", "Which microscope did you use?")
    reply = session.submit_request("The lattice light-sheet. 0.145 um, isotropic.", model=None, effort=None)
    nudge = learning_nudge(reply, session.snapshot()["requests"], "sess-1")
    assert "answers your question 'Which microscope did you use?'" in nudge and "bfs_remember" in nudge
    assert learning_nudge(reply, session.snapshot()["requests"], None) == "", "a new conversation has no question"
    assert learning_nudge(reply, session.snapshot()["requests"], "other") == ""


def test_a_correction_asks_claude_to_save_it_and_a_plain_follow_up_does_not(session):
    from bfs2.ui.assistant.notes import learning_nudge

    _answered(session, "Set the channels.", "I set the nuclear channel to 0.")
    corrected = session.submit_request("No, nuclei are channel 1.", model=None, effort=None)
    assert "corrects your previous reply" in learning_nudge(corrected, session.snapshot()["requests"], "sess-1")
    plain = session.submit_request("Run a trial.", model=None, effort=None)
    session.claim_next_request()
    session.answer_request(corrected["id"], "Fixed: nuclei are channel 1.", summary={"session_id": "sess-1"})
    assert learning_nudge(plain, session.snapshot()["requests"], "sess-1") == ""


def test_a_thumbs_down_asks_the_next_message_to_record_the_lesson_even_in_a_new_chat(session):
    from bfs2.ui.assistant.notes import learning_nudge

    first = _answered(session, "Which diameter?", "Use 30 px.")
    session.set_feedback(first["id"], "down")
    follow = session.submit_request("It should be 17 px for this objective.", model=None, effort=None)
    nudge = learning_nudge(follow, session.snapshot()["requests"], None)
    assert "marked your earlier reply as unhelpful" in nudge and "'Use 30 px.'" in nudge and "bfs_remember" in nudge
    with pytest.raises(ValueError, match="feedback"):
        session.set_feedback(first["id"], "meh")
    session.set_feedback(first["id"], None)
    assert learning_nudge(follow, session.snapshot()["requests"], None) == ""


def test_no_earlier_reply_means_no_learning_instruction(session):
    from bfs2.ui.assistant.notes import learning_nudge

    first = session.submit_request("Hello", model=None, effort=None)
    assert learning_nudge(first, session.snapshot()["requests"], "sess-1") == ""


def test_the_learning_instruction_rides_with_the_message(session):
    from bfs2.ui.assistant.router import build_prompt

    _answered(session, "Set the voxel size.", "Which microscope did you use?")
    session.remember_claude_session("sess-1")
    reply = session.submit_request("The lattice light-sheet.", model=None, effort=None)
    prompt = build_prompt(reply, session)
    assert prompt.index("Learning from the user") < prompt.index("The user wrote:")
    assert "Learning from the user" not in build_prompt(
        {"text": "hello"}, AssistantSession(session.project_root / "x", session.params_csv)
    )


def test_the_session_keeps_what_a_reply_saved_and_the_users_verdict(session):
    request = session.submit_request("hi", model=None, effort=None)
    revision = session.revision
    session.record_memory(request["id"], {"saved": [], "removed": []})
    assert session.revision == revision, "nothing learned, nothing recorded"
    change = {"saved": [{"note_id": "a1", "scope": "project", "text": "T."}], "removed": []}
    session.record_memory(request["id"], change)
    session.set_feedback(request["id"], "up")
    session.record_memory("unknown", change)
    session.set_feedback("unknown", "down")
    again = AssistantSession(session.project_root, session.params_csv).snapshot()["requests"][-1]
    assert again["memory"] == change and again["feedback"] == "up", "both survive a restart"

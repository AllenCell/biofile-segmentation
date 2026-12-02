"""The Home page's Claude panel: prompt, proposals the user applies, and Claude driving other pages."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("mcp")
from streamlit.testing.v1 import AppTest

from bfs2.config.params_io import ensure_default_params, load_params_csv
from bfs2.ui import assistant
from bfs2.ui.assistant.router import EFFORT_CHOICES, MODEL_CHOICES
from bfs2.ui.assistant.session import AssistantSession
from tests.test_ui.conftest import expanders

pytestmark = pytest.mark.integration

PANEL_APP = """
import streamlit as st
from bfs2.ui.streamlit_app.assistant_panel import (
    consume_assistant_updates,
    is_claude_window,
    open_claude_window_project,
    render_assistant_panel,
    render_assistant_watcher,
    render_claude_window,
    render_page_changes,
)
if is_claude_window():
    open_claude_window_project()
    render_claude_window()
else:
    consume_assistant_updates()
    page = st.session_state.get("current_page", "home")
    render_page_changes(page)
    if page == "home":
        render_assistant_panel()
    render_assistant_watcher(page)
"""


class StubRouter:
    """The router surface the panel uses, without launching anything."""

    def __init__(self, session: AssistantSession) -> None:
        self.session = session
        self.submitted: list[tuple[str, str | None, str | None]] = []
        self.cancelled = False

    def describe(self) -> dict:
        return {
            "hint": "Uses your local Claude Code.",
            "cli_found": True,
            "usable": True,
            "model_choices": list(MODEL_CHOICES),
            "effort_choices": list(EFFORT_CHOICES),
        }

    def submit(self, text, *, model=None, effort=None):
        if text == "fail":
            raise ValueError("Claude Code is installed but not signed in.")
        self.submitted.append((text, model, effort))
        return self.session.submit_request(text, model=model, effort=effort)

    def verify(self, *, model=None):
        return {"ok": True, "message": f"Signed in: {model or 'Claude'} answered in 1 s."}

    def cancel(self):
        self.cancelled = True


@pytest.fixture
def setup(tmp_path):
    csv = tmp_path / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    router = StubRouter(AssistantSession(tmp_path, csv))
    router.session.set_auto_apply(False)  # the approval flow; tests of auto-apply switch it back on
    key = str(Path(tmp_path).resolve())
    assistant._routers[key] = router  # type: ignore[assignment]
    at = AppTest.from_string(PANEL_APP, default_timeout=30)
    at.session_state["project_root"] = str(tmp_path)
    at.session_state["params_csv_path"] = csv
    at.session_state["params_project_root"] = str(tmp_path)
    at.session_state["params"] = load_params_csv(csv)
    yield at, router, csv
    assistant._routers.pop(key, None)


def _propose(router, name="voxel_xy_um", value="0.1625"):
    router.session.propose(
        [
            {
                "name": name,
                "stage": "metadata",
                "value": value,
                "reason": "From the file.",
                "evidence": "bfs_inspect_data",
            }
        ],
        request_id=None,
    )


def test_the_panel_offers_models_efforts_examples_and_a_prompt(setup):
    at, router, _csv = setup
    at.run()
    assert not at.exception
    assert any(head.value == "Ask Claude to set up your analysis" for head in at.header)
    model = at.selectbox(key="assistant_model")
    assert model.options == ["CLI default", *MODEL_CHOICES]
    at.button(key="assistant_example_Segment nuclei").click().run()
    assert "nuclei segmentation" in at.text_area(key="assistant_prompt").value


def test_send_passes_the_chosen_model_and_effort_and_clears_the_box(setup):
    at, router, _csv = setup
    at.run()
    at.selectbox(key="assistant_model").select("opus").run()
    at.selectbox(key="assistant_effort").select("xhigh").run()
    assert (router.session.model, router.session.effort) == ("opus", "xhigh")
    at.text_area(key="assistant_prompt").input("My data is in D:/plate1").run()
    at.button(key="assistant_send").click().run()
    assert not at.exception
    assert router.submitted == [("My data is in D:/plate1", "opus", "xhigh")]
    assert at.text_area(key="assistant_prompt").value == ""
    assert any("Claude is working" in md.value or "Waiting for Claude" in md.value for md in at.markdown)
    # While Claude works the Stop button replaces Check sign-in.
    at.button(key="assistant_stop").click().run()
    assert router.cancelled


def test_a_refused_send_is_explained_and_the_prompt_is_kept(setup):
    at, router, _csv = setup
    at.run()
    at.text_area(key="assistant_prompt").input("fail").run()
    at.button(key="assistant_send").click().run()
    assert any("not signed in" in err.value for err in at.error)
    assert at.text_area(key="assistant_prompt").value == "fail"


def test_check_sign_in_reports_the_result(setup):
    at, _router, _csv = setup
    at.run()
    at.button(key="assistant_check").click().run()
    assert any("Signed in" in s.value for s in at.success)


def test_answers_show_their_steps_and_what_answered(setup):
    at, router, _csv = setup
    session = router.session
    failed = session.submit_request("again", model=None, effort=None)
    session.claim_next_request()
    session.fail_request(failed["id"], "Claude Code exited with code 1")
    request = session.submit_request("hello", model="sonnet", effort="low")
    session.claim_next_request()
    session.note_request(request["id"], "Tool: bfs_status()")
    session.answer_request(
        request["id"],
        "All set.",
        summary={"model": "claude-sonnet-5", "effort": "low", "num_turns": 3, "duration_ms": 4000},
    )
    at.run()
    assert not at.exception
    assert any(md.value == "All set." for md in at.markdown)
    assert any("claude-sonnet-5, low effort, 4 s, 3 turns" == c.value for c in at.caption)
    at.query_params["view"] = "claude"
    at.run()
    assert any("exited with code 1" in e.value for e in at.error)


def test_applying_proposals_saves_them_and_reloads_every_page(setup):
    at, router, csv = setup
    _propose(router)
    _propose(router, "voxel_z_um", "0.5")
    at.run()
    assert not at.exception
    assert any("Claude proposes 2 change(s)" in md.value for md in at.markdown)
    at.button(key="assistant_apply").click().run()
    assert not at.exception
    saved = load_params_csv(csv)
    assert (saved["voxel_xy_um"], saved["voxel_z_um"]) == ("0.1625", "0.5")
    assert at.session_state["params"]["voxel_xy_um"] == "0.1625"
    assert at.session_state["_params_widget_reload_required"] is True
    assert router.session.pending_proposals() == []


def test_the_auto_apply_toggle_follows_the_session_and_saves_clicks(setup):
    at, router, _csv = setup
    at.run()
    router.session.set_auto_apply(True)  # e.g. switched on in another tab
    at.run()
    assert router.session.auto_apply is True and at.toggle(key="assistant_auto_apply").value is True
    at.toggle(key="assistant_auto_apply").set_value(False).run()
    assert router.session.auto_apply is False


def test_rejecting_proposals_leaves_the_csv_alone(setup):
    at, router, csv = setup
    _propose(router)
    before = load_params_csv(csv)
    at.run()
    at.button(key="assistant_reject").click().run()
    assert load_params_csv(csv) == before and router.session.pending_proposals() == []


def test_applying_a_new_input_resets_the_load_data_caches(setup, monkeypatch, tmp_path):
    from bfs2.ui.streamlit_app import assistant_panel
    from bfs2.ui.streamlit_app.pages import load_data

    calls: list[str] = []
    monkeypatch.setattr(load_data, "clear_file_caches", lambda: calls.append("files"))
    monkeypatch.setattr(load_data, "clear_dataset_state", lambda: calls.append("dataset"))
    monkeypatch.setattr(
        load_data, "_load_file_list_csv_into_state", lambda path, show_feedback: calls.append(Path(path).name)
    )
    _at, router, csv = setup
    router.session.propose(
        [
            {"name": "input_mode", "stage": "io", "value": "CSV File of Paths", "reason": "r", "evidence": "e"},
            {
                "name": "file_list_csv",
                "stage": "io",
                "value": str(tmp_path / "list.csv"),
                "reason": "r",
                "evidence": "e",
            },
        ],
        request_id=None,
    )
    ids = [p.id for p in router.session.pending_proposals()]

    import streamlit as st

    st.session_state["params"] = load_params_csv(csv)
    st.session_state["params_csv_path"] = csv
    st.session_state["project_root"] = str(csv.parent.parent)
    st.session_state["params_project_root"] = str(csv.parent.parent)
    updates = assistant_panel.apply_proposals(router, ids)
    assert set(updates) == {"input_mode", "file_list_csv"}
    assert calls == ["files", "dataset", "list.csv"]
    assert load_params_csv(csv)["input_mode"] == "CSV File of Paths"
    assert assistant_panel.apply_proposals(router, ids) == {}


def test_claude_can_open_a_page_and_its_saved_params_reload(setup):
    at, router, csv = setup
    at.run()
    router.session.request_navigation("segmentation")
    router.session.set_auto_apply(True)
    _propose(router)
    at.run()
    assert not at.exception
    assert at.session_state["current_page"] == "segmentation"
    assert at.session_state["params"]["voxel_xy_um"] == "0.1625"
    assert at.session_state["_assistant_params_revision"] == 1


def test_the_sidebar_follows_claude_on_other_pages(setup):
    at, router, _csv = setup
    at.session_state["current_page"] = "segmentation"
    at.run()
    assert not at.header  # nothing to show yet
    request = router.session.submit_request("go", model=None, effort=None)
    router.session.claim_next_request()
    router.session.answer_request(request["id"], "Done: proposed two settings.")
    _propose(router)
    at.run()
    assert not at.exception
    assert any(head.value == "Claude" for head in at.header)
    assert any("Done: proposed two settings." in c.value for c in at.caption)
    assert any("1 change(s) wait on Home" in md.value and "orange-badge" in md.value for md in at.markdown)


def test_without_a_project_the_panel_asks_for_one():
    at = AppTest.from_string(PANEL_APP, default_timeout=30)
    at.session_state["project_root"] = ""
    at.run()
    assert not at.exception
    assert any("Choose a project folder" in i.value for i in at.info)


@pytest.mark.parametrize("this_tabs_csv", [True, False], ids=["this-tabs-csv", "another-csv"])
def test_a_failed_save_keeps_the_proposals_pending(setup, monkeypatch, tmp_path, this_tabs_csv):
    import streamlit as st

    from bfs2.ui.streamlit_app import assistant_panel

    _at, router, csv = setup
    _propose(router)
    ids = [p.id for p in router.session.pending_proposals()]
    st.session_state["params_csv_path"] = csv if this_tabs_csv else tmp_path / "other.csv"

    def locked(*_args, **_kwargs):
        raise PermissionError("processing_parameters.csv is open in another program")

    monkeypatch.setattr(assistant_panel, "batch_update_params", locked)
    monkeypatch.setattr(assistant_panel, "update_params_in_csv", locked)
    with pytest.raises(PermissionError):
        assistant_panel.apply_proposals(router, ids)
    assert [p.id for p in router.session.pending_proposals()] == ids
    assert not (router.session.state_dir / "changes.jsonl").exists()


def test_auto_applied_input_changes_reset_load_data_like_manual_apply(setup, monkeypatch):
    from bfs2.ui.streamlit_app.pages import load_data

    at, router, _csv = setup
    calls: list[str] = []
    monkeypatch.setattr(load_data, "clear_file_caches", lambda: calls.append("files"))
    monkeypatch.setattr(load_data, "clear_dataset_state", lambda: calls.append("dataset"))
    at.run()
    router.session.set_auto_apply(True)
    _propose(router, "voxel_xy_um", "0.2")
    at.run()
    assert calls == []  # a calibration change leaves Load Data's caches alone
    router.session.propose(
        [{"name": "raw", "stage": "io", "value": "D:/new.nd2", "reason": "r", "evidence": "e"}], request_id=None
    )
    at.run()
    assert not at.exception
    assert calls == ["files", "dataset"]
    assert at.session_state["params"]["raw"] == "D:/new.nd2"


def test_a_new_input_reaches_the_load_data_widgets_instead_of_being_reverted(setup, monkeypatch, tmp_path):
    """Load Data's path box and mode radio are keyed apart from their params, so a stale value
    there was written back over Claude's change (seen live: raw reverted to empty)."""
    from bfs2.ui.streamlit_app.pages import load_data

    monkeypatch.setattr(load_data, "clear_file_caches", lambda: None)
    monkeypatch.setattr(load_data, "clear_dataset_state", lambda: None)
    image = tmp_path / "a.nd2"
    at = AppTest.from_string(
        "import streamlit as st\n"
        "from bfs2.ui.streamlit_app.assistant_panel import consume_assistant_updates\n"
        "from bfs2.ui.streamlit_app.pages.load_data import render_single_path_mode\n"
        "from bfs2.ui.streamlit_app.params import get_params\n"
        "consume_assistant_updates()\n"
        "render_single_path_mode(get_params())\n",
        default_timeout=30,
    )
    _at, router, csv = setup
    at.session_state["project_root"] = str(csv.parent.parent)
    at.session_state["params_csv_path"] = csv
    at.session_state["params_project_root"] = str(csv.parent.parent)
    at.session_state["params"] = load_params_csv(csv)
    at.run()  # the page is on screen with an empty path box
    assert at.text_input(key="raw_path_input").value == ""
    router.session.set_auto_apply(True)
    router.session.propose(
        [{"name": "raw", "stage": "io", "value": str(image), "reason": "r", "evidence": "e"}], request_id=None
    )
    at.run()
    assert at.text_input(key="raw_path_input").value == str(image)
    assert load_params_csv(csv)["raw"] == str(image)


def test_an_unusable_state_file_does_not_take_home_down(tmp_path):
    csv = tmp_path / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    state = tmp_path / ".bfs_assistant" / "state.json"
    state.parent.mkdir()
    for payload in ('["not", "a", "dict"]', '{"proposals": [{"name": "x"}]}', "{broken"):
        state.write_text(payload, encoding="utf-8")
        session = AssistantSession(tmp_path, csv)
        assert session.snapshot()["requests"] == [] and session.pending_proposals() == []


def test_a_router_that_cannot_start_is_reported_on_home(setup, monkeypatch):
    from bfs2.ui.streamlit_app import assistant_panel

    at, _router, _csv = setup

    def broken():
        raise RuntimeError("disk full")

    # The AppTest script imports this same module object, and monkeypatch restores it afterwards.
    monkeypatch.setattr(assistant_panel, "current_router", broken)
    at.run()
    assert not at.exception
    assert any("could not start" in e.value and "disk full" in e.value for e in at.error)


def _change_on(router, name="voxel_xy_um", value="0.1625", stage="metadata"):
    router.session.set_auto_apply(True)
    router.session.propose(
        [{"name": name, "stage": stage, "value": value, "reason": "From the file.", "evidence": "bfs_inspect_data"}],
        request_id=None,
    )


def test_a_new_session_applies_as_it_goes():
    import tempfile

    root = Path(tempfile.mkdtemp())
    assert AssistantSession(root, root / "p.csv").auto_apply is True


def test_the_page_claude_changed_shows_a_banner_that_can_be_hidden(setup):
    at, router, _csv = setup
    at.session_state["current_page"] = "load_data"
    _change_on(router)
    _change_on(router, "seg_nuclei_diameter", "30", stage="segment")
    at.run()
    assert not at.exception
    assert any("Claude changed 1 setting(s) on this page" in md.value for md in at.markdown)
    at.button(
        key=next(b.key for b in at.button if b.key.startswith("page_changes_load_data_") and b.key.endswith("_keep"))
    ).click().run()
    assert not any("Claude changed" in md.value for md in at.markdown)
    # The segmentation change is still listed for its own page.
    assert [c["name"] for c in router.session.applied_changes(stages={"segment"})] == ["seg_nuclei_diameter"]


def test_undo_restores_the_previous_value_unless_it_changed_since(setup):
    _at, router, csv = setup
    from bfs2.config.params_io import update_params_in_csv

    update_params_in_csv(csv, {"voxel_xy_um": "0.2", "voxel_z_um": "1"})
    _change_on(router, "voxel_xy_um", "0.1625")
    _change_on(router, "voxel_z_um", "0.5")
    first, second = router.session.applied_changes()  # newest first
    assert (first["name"], first["old"], first["new"]) == ("voxel_z_um", "1", "0.5")
    update_params_in_csv(csv, {"voxel_z_um": "0.7"})  # the user edited it afterwards
    revision = router.session.params_revision
    restored, skipped = router.session.undo_changes([first["id"], second["id"]])
    assert [c["name"] for c in restored] == ["voxel_xy_um"] and skipped == ["voxel_z_um"]
    saved = load_params_csv(csv)
    assert (saved["voxel_xy_um"], saved["voxel_z_um"]) == ("0.2", "0.7")
    assert router.session.params_revision == revision + 1
    assert [c["name"] for c in router.session.applied_changes()] == ["voxel_z_um"]
    assert '"status": "undone"' in (router.session.state_dir / "changes.jsonl").read_text(encoding="utf-8")
    assert router.session.undo_changes([second["id"]]) == ([], [])


def test_manual_apply_is_recorded_for_undo(setup):
    at, router, csv = setup
    _propose(router)
    at.run()
    at.button(key="assistant_apply").click().run()
    [change] = router.session.applied_changes()
    assert (change["name"], change["old"], change["new"], change["by"]) == ("voxel_xy_um", "", "0.1625", "user")


def test_the_claude_window_shows_the_whole_conversation_and_takes_no_navigation(setup):
    at, router, _csv = setup
    session = router.session
    for i in range(3):
        request = session.submit_request(f"question {i}", model=None, effort=None)
        session.claim_next_request()
        session.answer_request(request["id"], f"answer {i}")
    session.request_navigation("segmentation")
    _change_on(router)
    at.query_params["view"] = "claude"
    at.query_params["project"] = str(_csv.parent.parent)
    at.run()
    assert not at.exception
    assert any(t.value == "Claude for BFS2" for t in at.title)
    assert [md.value for md in at.markdown if md.value.startswith("answer")] == ["answer 0", "answer 1", "answer 2"]
    assert any("Settings Claude changed (1)" in e.label for e in expanders(at))
    assert session.take_navigation() == "segmentation", "only the BFS tab follows Claude's page changes"
    assert not at.chat_input, "the prompt sits under the model and effort pickers, not at the bottom"
    prompt = at.text_area(key="assistant_prompt")
    assert prompt.label == "Message to Claude"
    prompt.set_value("from the window")
    at.button(key="assistant_send").click().run()
    assert router.submitted[-1][0] == "from the window"
    assert at.text_area(key="assistant_prompt").value == "", "the box clears once the message is queued"


def _open_window(setup):
    at, router, csv = setup
    at.query_params["view"] = "claude"
    at.query_params["project"] = str(csv.parent.parent)
    at.run()
    assert not at.exception
    return at, router, csv.parent.parent


def test_the_claude_window_lists_adds_and_deletes_notes(setup, tmp_path, monkeypatch):
    from bfs2.ui.assistant.notes import add_note, list_notes

    monkeypatch.setenv("BFS_MEMORY_DIR", str(tmp_path / "memory"))
    at, _router, root = _open_window(setup)
    saved = add_note(root, "Reuse the crop box from the local file list for the S3 copy.", "project", by="claude")
    at.run()
    assert any(e.label == "Notes Claude keeps (1)" for e in expanders(at))
    at.button(key="assistant_note_add").click().run()
    assert any("needs text" in e.value for e in at.error) and len(list_notes(root)) == 1
    at.text_input(key="assistant_note_text").set_value("I always preview two scenes.")
    at.selectbox(key="assistant_note_scope").set_value("all_projects")
    at.button(key="assistant_note_add").click().run()
    assert not at.exception
    notes = list_notes(root)
    assert [(n.text, n.scope, n.by) for n in notes if n.note_id != saved.note_id] == [
        ("I always preview two scenes.", "all_projects", "user")
    ]
    at.multiselect(key="assistant_notes_delete").set_value([saved.note_id])
    at.button(key="assistant_notes_delete_btn").click().run()
    assert [n.text for n in list_notes(root)] == ["I always preview two scenes."]


def test_the_claude_window_writes_a_problem_report(setup, tmp_path, monkeypatch):
    import zipfile

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude_home"))
    at, _router, root = _open_window(setup)
    at.text_area(key="assistant_problem_text").set_value("It said it could not click Load Preview.")
    at.button(key="assistant_problem_create").click().run()
    assert not at.exception
    path = Path(at.session_state["_assistant_problem_report"])
    assert path.parent == root / ".bfs_assistant" / "reports"
    with zipfile.ZipFile(path) as bundle:
        readme = bundle.read("README.txt").decode()
        assert "It said it could not click Load Preview." in readme
        assert "params/processing_parameters.csv" in bundle.namelist()


def test_home_shows_only_the_latest_exchange(setup):
    at, router, _csv = setup
    session = router.session
    for i in range(2):
        request = session.submit_request(f"question {i}", model=None, effort=None)
        session.claim_next_request()
        session.answer_request(request["id"], f"answer {i}")
    at.run()
    assert [md.value for md in at.markdown if md.value.startswith("answer")] == ["answer 1"]
    assert any("Latest of 2 messages" in c.value for c in at.caption)


def test_the_window_url_carries_the_project():
    from bfs2.ui.streamlit_app.assistant_panel import claude_window_url

    assert claude_window_url("D:/proj a") == "?view=claude&project=D%3A%2Fproj+a"


LOAD_DATA_APP = """
import streamlit as st
from bfs2.ui.streamlit_app.pages.load_data import render_single_path_mode
from bfs2.ui.streamlit_app.params import get_params
render_single_path_mode(get_params())
"""


def test_a_typed_input_path_is_saved_and_an_outside_change_is_not_overwritten(setup, monkeypatch, tmp_path):
    from bfs2.config.params_io import update_params_in_csv
    from bfs2.ui.streamlit_app.pages import load_data

    cleared: list[str] = []
    monkeypatch.setattr(load_data, "clear_file_caches", lambda: cleared.append("files"))
    monkeypatch.setattr(load_data, "clear_dataset_state", lambda: cleared.append("dataset"))
    _at, _router, csv = setup
    at = AppTest.from_string(LOAD_DATA_APP, default_timeout=30)
    at.session_state["project_root"] = str(csv.parent.parent)
    at.session_state["params_csv_path"] = csv
    at.session_state["params_project_root"] = str(csv.parent.parent)
    at.session_state["params"] = load_params_csv(csv)
    at.run()
    typed = str(tmp_path / "typed.nd2")
    at.text_input(key="raw_path_input").input(typed).run()
    assert load_params_csv(csv)["raw"] == typed and cleared == ["files", "dataset"]
    # A change made outside the page (params reloaded) shows in the box and is not written back over.
    update_params_in_csv(csv, {"raw": "D:/other.nd2"})
    at.session_state["params"] = load_params_csv(csv)
    at.run()
    at.run()
    assert at.text_input(key="raw_path_input").value == "D:/other.nd2"
    assert load_params_csv(csv)["raw"] == "D:/other.nd2"


def test_with_follow_off_the_tab_stays_and_offers_claudes_page(setup):
    at, router, _csv = setup
    at.session_state["current_page"] = "segmentation"
    request = router.session.submit_request("go", model=None, effort=None)
    router.session.claim_next_request()
    router.session.answer_request(request["id"], "done")
    at.run()
    assert at.toggle(key="assistant_follow").value is True
    at.toggle(key="assistant_follow").set_value(False).run()
    router.session.request_navigation("load_data")
    at.run()
    assert not at.exception
    assert at.session_state["current_page"] == "segmentation"
    assert router.session.take_navigation() is None, "the request is consumed, not left to loop"
    assert any("Claude opened Load Data." == c.value for c in at.caption)
    at.button(key="assistant_go_suggested").click().run()
    assert at.session_state["current_page"] == "load_data"
    assert "_assistant_suggested_page" not in at.session_state


def test_with_follow_on_the_tab_follows_claude(setup):
    at, router, _csv = setup
    request = router.session.submit_request("go", model=None, effort=None)
    router.session.claim_next_request()
    router.session.answer_request(request["id"], "done")
    at.session_state["current_page"] = "segmentation"
    at.run()
    router.session.request_navigation("load_data")
    at.run()
    assert at.session_state["current_page"] == "load_data"


def test_apply_writes_the_csv_claude_works_on_not_this_tabs(tmp_path):
    """The Claude window opens on the project's default CSV; the BFS tab may run an imported one,
    which is the router's. Apply in the window used to write the default CSV instead."""
    import streamlit as st

    from bfs2.ui.streamlit_app import assistant_panel

    default_csv = tmp_path / "configs" / "processing_parameters.csv"
    imported = tmp_path / "imported" / "run_params.csv"
    for csv in (default_csv, imported):
        csv.parent.mkdir(parents=True)
        ensure_default_params(csv)
    router = StubRouter(AssistantSession(tmp_path, imported))
    router.session.set_auto_apply(False)
    _propose(router)
    st.session_state["params_csv_path"] = default_csv
    st.session_state["params_project_root"] = str(tmp_path)
    st.session_state["project_root"] = str(tmp_path)
    st.session_state["params"] = load_params_csv(default_csv)
    revision = router.session.params_revision
    updates = assistant_panel.apply_proposals(router, [p.id for p in router.session.pending_proposals()])
    assert updates == {"voxel_xy_um": "0.1625"}
    assert load_params_csv(imported)["voxel_xy_um"] == "0.1625"
    assert load_params_csv(default_csv)["voxel_xy_um"] != "0.1625"
    assert router.session.params_revision > revision  # the BFS tab reloads from it


PRESS_APP = """
import streamlit as st
from bfs2.ui.streamlit_app.assistant_panel import (
    apply_assistant_preview_scene,
    consume_assistant_updates,
    finish_assistant_press,
    pressed_by_assistant,
)
from bfs2.ui.streamlit_app.script_control import SCRIPT_CONTROL_EXCEPTIONS, is_rerun

def page():
    if st.session_state.get("current_page") != "load_data" or not st.session_state.get("draw_button", True):
        return
    if st.session_state.pop("rerun_first", False):
        st.rerun()  # e.g. Load Data rereading metadata before it draws the preview
    scene_opts = ["0: D6-5", "1: D6-6"]
    apply_assistant_preview_scene(scene_opts)
    scene = st.selectbox("Scene", scene_opts, 0, key="preview_scene")
    if st.button("Load Preview", key="load_preview_btn") or pressed_by_assistant("load_preview_btn"):
        st.session_state["previewed"] = scene

consume_assistant_updates()
try:  # as app.main does
    page()
except SCRIPT_CONTROL_EXCEPTIONS as exc:
    if not is_rerun(exc):
        finish_assistant_press()
    raise
else:
    finish_assistant_press()
"""


@pytest.fixture
def press_setup(setup):
    _at, router, csv = setup
    at = AppTest.from_string(PRESS_APP, default_timeout=30)
    for key in ("project_root", "params_csv_path", "params_project_root", "params"):
        at.session_state[key] = _at.session_state[key]
    return at, router.session


def test_claudes_press_opens_the_page_selects_the_scene_and_clicks(press_setup):
    at, session = press_setup
    at.session_state["current_page"] = "home"
    press_id = session.request_press("load_data", "load_preview_btn", scene=1)
    at.run()
    assert not at.exception
    assert at.session_state["current_page"] == "load_data"
    assert at.session_state["previewed"] == "1: D6-6"
    assert session.press_result(press_id)["status"] == "pressed"
    at.run()
    assert session.press_result(press_id)["status"] == "pressed", "one click, not one per rerun"


def test_a_button_the_page_did_not_draw_is_reported_not_clicked_later(press_setup):
    at, session = press_setup
    at.session_state["draw_button"] = False
    press_id = session.request_press("load_data", "load_preview_btn")
    at.run()
    assert session.press_result(press_id)["status"] == "not_shown"
    at.session_state["draw_button"] = True
    at.run()
    assert "previewed" not in at.session_state, "a stale press must not fire when the button appears"


def test_a_scene_the_file_lacks_fails_without_clicking(press_setup):
    at, session = press_setup
    press_id = session.request_press("load_data", "load_preview_btn", scene=5)
    at.run()
    assert not at.exception
    result = session.press_result(press_id)
    assert result["status"] == "failed" and "has 2 (0 to 1)" in result["detail"]
    assert "previewed" not in at.session_state


def test_a_page_that_reruns_before_drawing_the_button_keeps_the_press(press_setup):
    at, session = press_setup
    at.session_state["rerun_first"] = True
    press_id = session.request_press("load_data", "load_preview_btn")
    at.run()
    assert not at.exception
    assert session.press_result(press_id)["status"] == "pressed"
    assert at.session_state["previewed"] == "0: D6-5"


def test_a_press_claude_gave_up_on_is_never_clicked_late(press_setup):
    """The tool timed out while the tab still held the press: the tab must not click afterwards."""
    at, session = press_setup
    press_id = session.request_press("load_data", "load_preview_btn")
    at.session_state["current_page"] = "load_data"
    at.session_state["_assistant_press"] = session.take_press()
    assert session.finish_press(press_id, "not_shown", "timed out")
    at.run()
    assert "previewed" not in at.session_state
    assert session.press_result(press_id)["detail"] == "timed out", "Claude's report stands"

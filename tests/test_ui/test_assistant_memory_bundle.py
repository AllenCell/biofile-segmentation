"""Moving the assistant's memory to another workstation: export one zip, merge it, never overwrite silently."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest

from bfs2.ui.assistant.memory_bundle import (
    BUNDLE_FORMAT,
    BUNDLE_VERSION,
    MANIFEST,
    export_bytes,
    export_memory,
    import_memory,
)
from bfs2.ui.assistant.notes import add_note, list_notes, read_notes, remove_note

pytestmark = pytest.mark.unit

RUN = "20261001-090000-labpc-ab12"


def _recipe(root: Path, recipe_id: str, *, status="candidate", source_run=RUN, csv="Parameter,Value\na,1\n", **extra):
    folder = root / "recipes"
    folder.mkdir(parents=True, exist_ok=True)
    data = {"recipe_id": recipe_id, "status": status, "source_run": source_run, "created_at": "2026-10-01T09:30:00"}
    data.update(extra)
    (folder / f"{recipe_id}.json").write_text(json.dumps(data), encoding="utf-8")
    (folder / f"{recipe_id}.csv").write_text(csv, encoding="utf-8")


def _store(root: Path, project: Path) -> None:
    """A workstation's memory: notes for all projects, a recipe, its run, a known-bad entry and config."""
    root.mkdir(parents=True, exist_ok=True)
    add_note(project, "Nuclei are always channel 1.", "all_projects", by="claude")
    gone = add_note(project, "Deleted before the export.", "all_projects", by="user")
    remove_note(project, gone.note_id)
    add_note(project, "This project's crop box is fixed.", "project", by="claude")
    _recipe(root, "lattice_nuclei")
    runs = root / "runs" / "2026-10-01"
    runs.mkdir(parents=True)
    (runs / f"{RUN}.json").write_text(json.dumps({"run_id": RUN, "outcome": "ok"}), encoding="utf-8")
    (runs / f"{RUN}.csv").write_text("Parameter,Value\na,1\n", encoding="utf-8")
    (runs / f"{RUN}.files.csv").write_text("path\ns3://b/x.czi\n", encoding="utf-8")
    (root / "known_bad.jsonl").write_text(json.dumps({"run_id": RUN, "reason": "too dim"}) + "\n", encoding="utf-8")
    (root / "config.json").write_text('{"qc": {}}\n', encoding="utf-8")
    (root / "index.md").write_text("# generated\n", encoding="utf-8")


@pytest.fixture
def machines(tmp_path, monkeypatch):
    """The old workstation's store (BFS_MEMORY_DIR during setup) and an empty new one."""
    old, new = tmp_path / "old_memory", tmp_path / "new_memory"
    monkeypatch.setenv("BFS_MEMORY_DIR", str(old))
    _store(old, tmp_path / "project")
    monkeypatch.setenv("BFS_MEMORY_DIR", str(new))
    return old, new


def test_an_export_merged_on_a_new_workstation_carries_everything_but_project_notes(machines, tmp_path):
    old, new = machines
    bundle = tmp_path / "memory.zip"
    counts = export_memory(bundle, old)
    assert counts == {"notes": 1, "recipes": 1, "runs": 1, "known_bad": 1, "config": 1}
    with zipfile.ZipFile(bundle) as archive:
        names = set(archive.namelist())
        manifest = json.loads(archive.read(MANIFEST))
    assert manifest["format"] == BUNDLE_FORMAT and manifest["version"] == BUNDLE_VERSION
    assert "index.md" not in names, "regenerated on import, never copied"
    assert not any(".bfs_assistant" in n for n in names), "project notes move with the project folder"

    report = import_memory(bundle)  # into BFS_MEMORY_DIR, the new workstation
    assert not report.conflicts and not report.ignored
    assert [n.text for n in list_notes(tmp_path / "elsewhere")] == ["Nuclei are always channel 1."]
    assert "Deleted before the export." not in (new / "assistant_notes.jsonl").read_text(encoding="utf-8")
    for name in ("recipes/lattice_nuclei.json", "recipes/lattice_nuclei.csv", f"runs/2026-10-01/{RUN}.files.csv"):
        assert (new / name).read_bytes() == (old / name).read_bytes(), name
    assert (new / "index.md").exists() and "lattice_nuclei" in (new / "index.md").read_text(encoding="utf-8")
    assert report.summary().startswith("Imported memory: 7 added, 0 updated")


def test_merging_twice_adds_nothing_and_never_overwrites_local_edits(machines, tmp_path):
    old, new = machines
    data = export_bytes(old)
    import_memory(io.BytesIO(data))
    (new / "config.json").write_text('{"qc": {"segment": {}}}\n', encoding="utf-8")  # edited on the new machine
    add_note(tmp_path / "p", "Learned on the new workstation.", "all_projects", by="claude")
    again = import_memory(io.BytesIO(data))
    assert not again.added and not again.updated
    assert "config.json" in again.conflicts
    assert (new / "config.json").read_text(encoding="utf-8") == '{"qc": {"segment": {}}}\n'
    assert len(read_notes(new / "assistant_notes.jsonl", "all_projects")) == 2


def test_a_recipe_takes_the_newer_state_and_a_different_recipe_with_the_same_id_is_kept_beside_it(machines, tmp_path):
    old, new = machines
    _recipe(new, "lattice_nuclei")  # the same recipe, still a candidate here
    _recipe(old, "lattice_nuclei", status="validated", approved_at="2026-10-02T10:00:00")
    _recipe(new, "spinning_disk", source_run="20260901-080000-other-cd34", csv="Parameter,Value\nb,2\n")
    _recipe(old, "spinning_disk", csv="Parameter,Value\nb,9\n")
    _recipe(new, "newer_here", status="retired", retired_at="2026-10-05T00:00:00")
    _recipe(old, "newer_here", status="validated", approved_at="2026-10-03T00:00:00")
    report = import_memory(io.BytesIO(export_bytes(old)))
    assert json.loads((new / "recipes" / "lattice_nuclei.json").read_text(encoding="utf-8"))["status"] == "validated"
    assert "recipe lattice_nuclei: candidate -> validated" in report.updated
    assert (new / "recipes" / "spinning_disk.csv").read_text(encoding="utf-8").endswith("b,2\n"), "local kept"
    renamed = json.loads((new / "recipes" / "spinning_disk_2.json").read_text(encoding="utf-8"))
    assert renamed["recipe_id"] == "spinning_disk_2"
    assert json.loads((new / "recipes" / "newer_here.json").read_text(encoding="utf-8"))["status"] == "retired"
    assert any(c.startswith("recipe newer_here") for c in report.conflicts)


def test_merging_a_same_id_recipe_again_keeps_one_copy_and_takes_its_newer_state(machines):
    old, new = machines
    _recipe(new, "spinning_disk", source_run="20260901-080000-other-cd34", csv="Parameter,Value\nb,2\n")
    _recipe(old, "spinning_disk", csv="Parameter,Value\nb,9\n")
    import_memory(io.BytesIO(export_bytes(old)))
    again = import_memory(io.BytesIO(export_bytes(old)))
    assert "recipe spinning_disk (already here as spinning_disk_2)" in again.skipped
    assert sorted(p.stem for p in (new / "recipes").glob("spinning_disk*.json")) == ["spinning_disk", "spinning_disk_2"]

    _recipe(old, "spinning_disk", csv="Parameter,Value\nb,9\n", status="validated", approved_at="2026-10-02T10:00:00")
    third = import_memory(io.BytesIO(export_bytes(old)))
    assert "recipe spinning_disk as spinning_disk_2: candidate -> validated" in third.updated
    copy = json.loads((new / "recipes" / "spinning_disk_2.json").read_text(encoding="utf-8"))
    assert copy["recipe_id"] == "spinning_disk_2" and copy["status"] == "validated"
    assert sorted(p.stem for p in (new / "recipes").glob("spinning_disk*.json")) == ["spinning_disk", "spinning_disk_2"]


def test_a_differing_run_log_is_reported_not_replaced(machines):
    old, new = machines
    run = new / "runs" / "2026-10-01" / f"{RUN}.json"
    run.parent.mkdir(parents=True)
    run.write_text(json.dumps({"run_id": RUN, "outcome": "failed"}), encoding="utf-8")
    report = import_memory(io.BytesIO(export_bytes(old)))
    assert f"runs/2026-10-01/{RUN}.json" in report.conflicts
    assert "failed" in run.read_text(encoding="utf-8")


def _zip(members: dict[str, str]) -> io.BytesIO:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in members.items():
            archive.writestr(name, text)
    buffer.seek(0)
    return buffer


def test_an_import_checks_the_format_and_version_before_touching_anything(machines):
    _old, new = machines
    with pytest.raises(ValueError, match="not a zip"):
        import_memory(io.BytesIO(b"plain text"))
    with pytest.raises(ValueError, match="no readable"):
        import_memory(_zip({"assistant_notes.jsonl": ""}))
    with pytest.raises(ValueError, match="format 'other'"):
        import_memory(_zip({MANIFEST: json.dumps({"format": "other", "version": 1})}))
    newer = json.dumps({"format": BUNDLE_FORMAT, "version": BUNDLE_VERSION + 1})
    with pytest.raises(ValueError, match="Update BFS2"):
        import_memory(_zip({MANIFEST: newer, "known_bad.jsonl": "{}\n"}))
    assert not new.exists() or not any(new.iterdir())


def test_an_import_ignores_paths_outside_the_store_layout(machines, tmp_path):
    _old, new = machines
    manifest = json.dumps({"format": BUNDLE_FORMAT, "version": BUNDLE_VERSION})
    report = import_memory(
        _zip(
            {
                MANIFEST: manifest,
                "../escape.txt": "x",
                "recipes/../../escape.json": "{}",
                "recipes/half.json": "{}",
                "notes.txt": "x",
            }
        )
    )
    assert sorted(report.ignored) == [
        "../escape.txt",
        "notes.txt",
        "recipe half (needs both its .json and .csv)",
        "recipes/../../escape.json",
    ]
    assert not (tmp_path / "escape.txt").exists() and not (new / "recipes").exists()


def test_a_recipe_json_that_is_not_an_object_is_ignored_not_fatal(machines):
    _old, new = machines
    manifest = json.dumps({"format": BUNDLE_FORMAT, "version": BUNDLE_VERSION})
    report = import_memory(
        _zip({MANIFEST: manifest, "recipes/listy.json": "[1, 2]", "recipes/listy.csv": "Parameter,Value\n"})
    )
    assert report.ignored == ["recipe listy (unreadable .json)"]
    assert not (new / "recipes" / "listy.json").exists()


def test_notes_in_the_bundle_are_the_live_ones(machines):
    old, _new = machines
    with zipfile.ZipFile(io.BytesIO(export_bytes(old))) as archive:
        lines = archive.read("assistant_notes.jsonl").decode().splitlines()
    assert [json.loads(line)["text"] for line in lines] == ["Nuclei are always channel 1."]


def test_files_written_with_windows_line_endings_are_not_reported_as_different(machines):
    old, new = machines
    import_memory(io.BytesIO(export_bytes(old)))
    # The exporting workstation wrote LF and this one CRLF (recipes' text-mode writes on Windows). Both
    # copies are normalized first: on Windows the fixture's own text-mode writes already left CRLF.
    for name in ("config.json", "recipes/lattice_nuclei.csv"):
        for store, ending in ((old, b"\n"), (new, b"\r\n")):
            path = store / name
            path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", ending))
    report = import_memory(io.BytesIO(export_bytes(old)))
    assert not report.conflicts and not report.added


@pytest.mark.integration
def test_bfs_memory_export_and_merge_run_through_the_console(machines, tmp_path, monkeypatch, capsys):
    """Through the console Fire routes `bfs` to, not BFS2CLI directly (CLAUDE.md: unreachable commands)."""
    import fire

    from bfs2.cli_entry import BFS2Console

    old, new = machines
    bundle = tmp_path / "moved.zip"
    monkeypatch.setenv("BFS_MEMORY_DIR", str(old))
    fire.Fire(BFS2Console(), command=["memory", "where"])
    fire.Fire(BFS2Console(), command=["memory", "export", str(bundle)])
    with pytest.raises(ValueError, match="already exists"):
        fire.Fire(BFS2Console(), command=["memory", "export", str(bundle)])
    monkeypatch.setenv("BFS_MEMORY_DIR", str(new))
    fire.Fire(BFS2Console(), command=["memory", "merge", str(bundle)])
    out = capsys.readouterr().out
    assert f"Memory store: {old} (BFS_MEMORY_DIR={old})" in out and "1 note(s) for all projects, 1 recipe(s)" in out
    assert f"Exported 1 note(s), 1 recipe(s), 1 run log(s) and 1 known-bad entr(ies) to {bundle}" in out
    assert "Imported memory: 7 added" in out
    assert (new / "recipes" / "lattice_nuclei.json").exists()


def test_a_git_union_merge_of_two_workstations_notes_keeps_both_and_honours_deletions(tmp_path):
    """The guide's git setup merges notes with merge=union, which may put a deletion before the note it deletes."""
    path = tmp_path / "assistant_notes.jsonl"
    path.write_text(
        '{"note_id": "base", "deleted": "2026-10-03T00:00:00"}\n'
        '{"note_id": "ws2", "text": "From workstation 2.", "created": "2026-10-03T00:00:00", "by": "claude"}\n'
        '{"note_id": "base", "text": "Deleted on workstation 2.", "created": "2026-10-01T00:00:00", "by": "user"}\n'
        '{"note_id": "ws1", "text": "From workstation 1.", "created": "2026-10-02T00:00:00", "by": "user"}\n',
        encoding="utf-8",
    )
    assert sorted(n.note_id for n in read_notes(path, "all_projects")) == ["ws1", "ws2"]


def test_the_assistant_is_told_how_to_move_memory_and_everything_it_names_exists(tmp_path, monkeypatch):
    """SYSTEM_PROMPT gives the three ways; the button, variable, store path and guide section it names are real
    (the commands are routed by test_bfs_memory_export_and_merge_run_through_the_console)."""
    from bfs2.recipes import MEMORY_ENV
    from bfs2.ui.assistant.router import SYSTEM_PROMPT, recipe_index

    for phrase in ("Export memory", "bfs memory export", "bfs memory merge", MEMORY_ENV, "private git repository"):
        assert phrase in SYSTEM_PROMPT
    assert "conflict copy beside it, they copy its lines onto the end of assistant_notes.jsonl" in SYSTEM_PROMPT
    assert "starts empty, so they run bfs memory export before changing it, then bfs memory merge" in SYSTEM_PROMPT
    repo = Path(__file__).parents[2]
    panel = (repo / "bfs2" / "ui" / "streamlit_app" / "assistant_panel.py").read_text(encoding="utf-8")
    assert 'button("Export memory"' in panel
    monkeypatch.setenv(MEMORY_ENV, str(tmp_path))
    assert f"store: {tmp_path}" in recipe_index()  # "the memory store each message names"
    guide = (repo / "docs" / "claude-assistant.md").read_text(encoding="utf-8")
    assert "### Moving memory between your workstations" in guide and "*.jsonl merge=union" in guide
    assert "copy that file's lines onto the end of `assistant_notes.jsonl`" in guide  # the conflict-copy step
    assert "A new `BFS_MEMORY_DIR` starts empty." in guide

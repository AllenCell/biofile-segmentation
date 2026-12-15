"""The triage-track-cases skill's helper scripts (personal repo only: .claude/ is never mirrored)."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from bfs2.utils.xp import get_array_module
from bfs2.visualization.track_review_launch import TrackReviewRequest, build_case_sheet
from tests.test_track_review import _edit_manifest, package  # noqa: F401  (fixture)

xp = get_array_module("numpy")
SCRIPTS = Path(__file__).resolve().parents[1] / ".claude/skills/triage-track-cases/scripts"
pytestmark = pytest.mark.skipif(not SCRIPTS.is_dir(), reason="the skill lives only in the personal repo")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sheet(package):  # noqa: F811
    build_case_sheet(TrackReviewRequest(_edit_manifest(package, cases="cases.built.csv")))
    return package / "cases.built.csv"


def _triage(path: Path, entries: list[dict]) -> Path:
    out = path.parent / "triage.json"
    out.write_text(json.dumps(entries), encoding="utf-8")
    return out


@pytest.mark.unit
def test_case_montage_rows_parses_ranges_and_drops_out_of_range_rows():
    montage = _load("case_montage")
    assert montage._rows("", 3) == [0, 1, 2]
    assert montage._rows("0-1,5,2", 4) == [0, 1, 2]


@pytest.mark.unit
def test_case_montage_size_follows_the_nucleus_and_keeps_a_minimum():
    montage = _load("case_montage")
    assert montage._size("700", 0.145, 0.145, 0, 0) == (91, 22)
    assert montage._size("0.1", 0.1, 1.0, 0, 0) == (16, 1)
    assert montage._size("", 0.1, 0.1, 0, 0) == (48, 6)
    assert montage._size("700", 0.145, 0.145, 20, 3) == (20, 3)


@pytest.mark.unit
def test_case_montage_outline_marks_every_side_of_a_nucleus():
    montage = _load("case_montage")
    mask = xp.zeros((5, 5), dtype=int)
    mask[1:4, 1:4] = 1
    edge = montage._outline(mask)
    assert int(edge.sum()) == 8 and not edge[2, 2]


@pytest.mark.unit
def test_case_montage_main_writes_one_png_per_case(package, sheet):  # noqa: F811
    montage = _load("case_montage")
    montage.main([str(package / "review.json"), "--out", str(package / "montages")])
    names = sorted(p.name for p in (package / "montages").glob("*.png"))
    frame = pd.read_csv(sheet, dtype=str, keep_default_na=False)
    assert len(names) == len(frame) and names[0].startswith("0000_")


@pytest.mark.unit
def test_case_montage_outlines_the_row_mask_label_at_the_case_frame(package, monkeypatch):  # noqa: F811
    montage = _load("case_montage")
    footprints = []
    outline = montage._outline

    def spy(mask):
        if mask.dtype == int:  # a track footprint; the grey outlines pass the uint16 labels
            footprints.append(int(mask.sum()))
        return outline(mask)

    monkeypatch.setattr(montage, "_outline", spy)
    # Row 0 is track 9 with mask_label 3: the masks hold label 3 at T100, and the record names no label.
    montage.main([str(package / "review.json"), "--out", str(package / "montages"), "--rows", "0"])
    assert footprints == [1, 0]  # the case frame outlines label 3; T101 has no label 9


@pytest.mark.unit
def test_case_montage_renders_the_rows_of_the_annotations_file(package, sheet):  # noqa: F811
    frame = pd.read_csv(sheet, dtype=str, keep_default_na=False)
    mine = package / "mine.csv"
    frame.iloc[::-1].to_csv(mine, index=False)  # the reviewer's sheet lists the cases in another order
    _load("case_montage").main(
        [
            str(package / "review.json"),
            "--out",
            str(package / "montages"),
            "--rows",
            "0",
            "--annotations-file",
            str(mine),
        ]
    )
    wanted = re.sub(r"[^A-Za-z0-9_.-]+", "_", frame.iloc[-1].case_id)
    assert [p.name for p in (package / "montages").glob("*.png")] == [f"0000_{wanted}.png"]


@pytest.mark.unit
def test_apply_triage_writes_claude_columns_and_resorts(sheet):
    frame = pd.read_csv(sheet, dtype=str, keep_default_na=False)
    last = frame.iloc[-1]
    _load("apply_triage").main(
        [
            str(sheet),
            str(
                _triage(
                    sheet,
                    [
                        {
                            "tracker": last.tracker,
                            "case_id": last.case_id,
                            "priority": 1,
                            "claude_class": "continuation_relabel",
                            "claude_confidence": "high",
                            "claude_rationale": "same nucleus",
                            "question": "Do the two ids show one nucleus?",
                        }
                    ],
                )
            ),
        ]
    )
    out = pd.read_csv(sheet, dtype=str, keep_default_na=False)
    assert len(out) == len(frame) and out.iloc[0].case_id == last.case_id
    assert (out.iloc[0].priority, out.iloc[0].claude_class) == ("1", "continuation_relabel")
    assert sheet.with_suffix(".csv.before-triage.bak").exists()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"tracker": "NOPE", "case_id": "x"}, "matches 0 rows"),
        ({"verdict": "good"}, "cannot write"),
        ({"priority": 5}, "priority must be"),
        ({"claude_class": "mitosis"}, "is not one of"),
    ],
)
def test_apply_triage_refuses_bad_entries(sheet, entry, message):
    first = pd.read_csv(sheet, dtype=str, keep_default_na=False).iloc[0]
    entry = {"tracker": first.tracker, "case_id": first.case_id, **entry}
    with pytest.raises(SystemExit, match=message):
        _load("apply_triage").main([str(sheet), str(_triage(sheet, [entry]))])


@pytest.mark.unit
def test_apply_triage_refuses_reviewed_sheets_old_format_and_autosaves(sheet):
    apply_triage = _load("apply_triage")
    keyed = sheet.parent / "keyed.json"
    keyed.write_text(json.dumps({"T1:unlinked1": {"priority": 1}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="must be a list"):
        apply_triage.main([str(sheet), str(keyed)])
    autosave = sheet.with_name(sheet.stem + "_autosave.csv")
    autosave.write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="opens it instead"):
        apply_triage.main([str(sheet), str(_triage(sheet, []))])
    autosave.unlink()
    frame = pd.read_csv(sheet, dtype=str, keep_default_na=False)
    frame.loc[0, "verdict"] = "good"
    frame.to_csv(sheet, index=False)
    with pytest.raises(SystemExit, match="already holds reviewer entries"):
        apply_triage.main([str(sheet), str(_triage(sheet, []))])

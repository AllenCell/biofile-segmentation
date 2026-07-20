"""Tests for scripts/build_filelists_from_issues.py — the issues -> filelists driver."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import build_filelists_from_issues as bfi  # noqa: E402

pytestmark = pytest.mark.unit


def _issue(number: int, barcode: str, *, labels: list[str] | None = None) -> dict:
    return {
        "number": number,
        "title": barcode,
        "body": (
            "Label free training data\n\nBlack reference\n"
            "FMS file ID: 292c5b60eeb741a9832d7d011acf774a\n"
            r"VAST file path: \\allen\programs\allencell\data\proj0\29\br_20260428.nd2"
        ),
        "labels": [{"name": n} for n in (labels or ["dataset"])],
    }


def test_plan_builds_keeps_valid_issues_in_order():
    issues = [_issue(69, "3500008771"), _issue(70, "3500008806")]
    plan = bfi.plan_builds(issues)
    assert [(n, bc) for n, bc, _t, _b in plan] == [(69, "3500008771"), (70, "3500008806")]


def test_plan_builds_skips_status_labelled_issue():
    issues = [_issue(69, "3500008771", labels=["dataset", "bfs-done"]), _issue(70, "3500008806")]
    plan = bfi.plan_builds(issues)
    assert [bc for _n, bc, _t, _b in plan] == ["3500008806"]


def test_plan_builds_skips_done_barcode():
    issues = [_issue(69, "3500008771"), _issue(70, "3500008806")]
    plan = bfi.plan_builds(issues, done_barcodes={"3500008771"})
    assert [bc for _n, bc, _t, _b in plan] == ["3500008806"]


def test_plan_builds_skips_unparseable_title():
    issues = [_issue(69, "3500008771"), {"number": 71, "title": "no-barcode", "body": "", "labels": []}]
    plan = bfi.plan_builds(issues)
    assert [bc for _n, bc, _t, _b in plan] == ["3500008771"]


_SCOPE_ISSUES = [_issue(69, "3500008771"), _issue(70, "3500008806"), _issue(71, "3500008807"), _issue(72, "3500008808")]


def _nums(issues: list[dict]) -> list[int]:
    return [i["number"] for i in issues]


def test_select_issues_by_scope_empty_keeps_all():
    assert _nums(bfi.select_issues_by_scope(_SCOPE_ISSUES, "")) == [69, 70, 71, 72]
    assert _nums(bfi.select_issues_by_scope(_SCOPE_ISSUES, "all")) == [69, 70, 71, 72]


def test_select_issues_by_scope_range():
    assert _nums(bfi.select_issues_by_scope(_SCOPE_ISSUES, "70-71")) == [70, 71]


def test_select_issues_by_scope_list():
    assert _nums(bfi.select_issues_by_scope(_SCOPE_ISSUES, "69,72")) == [69, 72]


def test_select_issues_by_scope_range_with_exclusion():
    assert _nums(bfi.select_issues_by_scope(_SCOPE_ISSUES, "69-72,!70")) == [69, 71, 72]


def test_select_issues_by_scope_barcode():
    assert _nums(bfi.select_issues_by_scope(_SCOPE_ISSUES, "3500008807")) == [71]


def test_main_errors_when_base_params_missing(tmp_path, capsys):
    rc = bfi.main(["--base-params", str(tmp_path / "nope.csv"), "--output-root", str(tmp_path / "out")])
    assert rc == 2
    assert "base params CSV not found" in capsys.readouterr().err


def test_main_errors_when_base_params_inside_output_root(tmp_path, capsys):
    out = tmp_path / "out"
    (out / "3500008771").mkdir(parents=True)
    base = out / "3500008771" / "3500008771.processing_parameters.csv"
    base.write_text("Parameter,Value\n")
    rc = bfi.main(["--base-params", str(base), "--output-root", str(out)])
    assert rc == 2
    assert "inside --output-root" in capsys.readouterr().err

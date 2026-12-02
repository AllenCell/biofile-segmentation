"""The Preprocess page's cross-project profile: session mirroring of the written constants and the summary."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("scipy")

from bfs2.config.params_io import load_params_csv  # noqa: E402
from bfs2.preprocessing import denoise_profile as dp  # noqa: E402
from bfs2.ui.streamlit_app.pages import preprocessing as page  # noqa: E402
from tests.test_preprocessing.test_denoise_profile import _fake_runner, _project  # noqa: E402


@pytest.fixture(autouse=True)
def _fake_cp3(monkeypatch):
    monkeypatch.setattr(dp, "run_runner_profile", _fake_runner)


@pytest.mark.unit
def test_profile_session_updates_mirror_the_rows_written_to_this_projects_csv(tmp_path):
    """Test the updates equal the CSV rows the profile wrote, and are empty for a failure or another project."""
    from bfs2.api import run_denoise_profile

    root = _project(tmp_path / "A", gain=1.0, n_scenes=2, n_t=2)
    result = run_denoise_profile(dp.profile_request_from_params(root)).to_dict()
    updates = page.profile_session_updates(result, root)
    written = load_params_csv(dp.project_params_csv(root))
    assert {"const_ch0_raw_max", "const_ch0_out_min", "const_ch0_out_max", "denoise_profile_json"} <= set(updates)
    assert all(written[k] == v for k, v in updates.items())
    assert page.profile_session_updates(result, tmp_path / "other") == {}
    assert page.profile_session_updates({"success": False, "json_path": None}, root) == {}


@pytest.mark.unit
def test_profile_summary_shows_the_table_and_every_warning(monkeypatch):
    """Test a completed job draws its warnings and per-plate table, and a failed one its error."""
    st = MagicMock()
    monkeypatch.setattr(page, "st", st)
    rows = [{"plate": "A", "flags": ""}, {"plate": "B", "flags": "clipping"}]
    ok = {"success": True, "json_path": "p.json", "plates": rows, "warnings": ["B clips", "low headroom"]}
    page._render_denoise_profile_summary(SimpleNamespace(status="completed", result=ok))
    assert [c.args[0] for c in st.warning.call_args_list] == ["B clips", "low headroom"]
    assert st.dataframe.call_args.args[0] == rows
    assert "2 plate(s)" in st.success.call_args.args[0]
    failed = {"success": False, "error_message": "no processing parameters"}
    page._render_denoise_profile_summary(SimpleNamespace(status="failed", result=failed))
    assert "no processing parameters" in st.error.call_args.args[0]


@pytest.mark.unit
def test_the_profile_job_panel_shows_while_denoising_is_off(monkeypatch, tmp_path):
    """Test a profile job stays visible (and can be acknowledged) when denoising is switched off."""
    sm = MagicMock()
    sm.get.return_value = False
    panels = []
    st = MagicMock()
    st.columns.side_effect = lambda spec, **kw: [
        MagicMock() for _ in range(spec if isinstance(spec, int) else len(spec))
    ]
    monkeypatch.setattr(page, "st", st)
    monkeypatch.setattr(page, "sm", sm)
    monkeypatch.setattr(page, "section", lambda *a, **k: None)
    monkeypatch.setattr(
        page, "get_state", lambda key, default=None: str(tmp_path) if key == "project_root" else default
    )
    monkeypatch.setattr(page, "render_job_panel", lambda stage, root, **kw: panels.append((stage, root)))
    page.render_denoise_tab({})
    assert panels == [("denoise_profile", tmp_path)]

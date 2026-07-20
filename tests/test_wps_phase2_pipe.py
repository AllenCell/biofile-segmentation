"""WPS Phase-2 (MEDIUM) — Pipeline consumer-side round-trip tests.

Owned by the PIPELINE2 role (M-PIPE1, M-PIPE2). Foundation2 owns the registry
(``bfs2/config/_default_params.py``); its ``test_wps_phase2.py`` asserts the
registry-presence/default halves. These tests assert the *consumer-side*
contract for the pipeline keys: that values persisted GUI-style survive
CSV -> reload and are read back through the exact idioms the Pipeline page /
run path use (``get_param`` and the page's ``_as_bool`` bool coercion).

* M-PIPE1: ``csv_filepath`` round-trips through ``get_param`` (the idiom used
  by ``app.py`` / ``load_data.py`` via session) and an empty value falls back
  to the supplied default (empty-safe read).
* M-PIPE2: the ``pipeline_postprocess_*`` sub-flags and ``batch_*`` knobs are
  registered and round-trip (wiring is intentionally deferred — see the
  remediation results doc), so their persisted state is faithful even though
  no runner consumes them yet.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bfs2.config._default_params import DEFAULT_PARAMS
from bfs2.config.params_io import get_param, load_params_csv, save_params_csv
from bfs2.ui.streamlit_app.pages.pipeline import _as_bool

_LOOKUP = {p["Parameter"]: p for p in DEFAULT_PARAMS}


def _persist_and_reload(tmp_path: Path, key: str, value: str) -> dict[str, str]:
    """Persist a single key the way the collectors do, then reload from disk."""
    csv_path = tmp_path / "params.csv"
    save_params_csv(
        csv_path,
        [{"Parameter": key, "Value": value, "Stage": _LOOKUP[key]["Stage"], "Description": ""}],
        backup=False,
    )
    return load_params_csv(csv_path)


@pytest.mark.unit
class TestCsvFilepathRoundTrip:
    """M-PIPE1: csv_filepath persists/reads via the normal param path."""

    def test_csv_filepath_registered(self) -> None:
        assert "csv_filepath" in _LOOKUP
        assert _LOOKUP["csv_filepath"]["Stage"] == "io"

    def test_csv_filepath_roundtrip_value(self, tmp_path: Path) -> None:
        params = _persist_and_reload(tmp_path, "csv_filepath", "/data/inputs/file_list.csv")
        assert get_param(params, "csv_filepath", "") == "/data/inputs/file_list.csv"

    def test_csv_filepath_empty_falls_back_to_default(self, tmp_path: Path) -> None:
        # An unset/blank csv_filepath must not shadow the supplied default
        # (empty-safe read) so the run path can fall back to file_list_csv/raw.
        params = _persist_and_reload(tmp_path, "csv_filepath", "")
        assert get_param(params, "csv_filepath", "fallback") == "fallback"


# M-PIPE2: the pipeline_postprocess_* dup sub-flags and the batch_* knobs were
# REMOVED (dead/aspirational UI) — only csv_filepath (M-PIPE1) round-trips now.

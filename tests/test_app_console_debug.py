"""Verify every page's Debug Mode checkbox drives the global console log level
with LAST-WRITER-WINS semantics: whichever box the user just toggled sets the
global, regardless of the other boxes' states.
"""

from __future__ import annotations

import pytest

from bfs2.ui.streamlit_app.app import DEBUG_MODE_FLAGS, resolve_console_debug

pytestmark = pytest.mark.unit


def test_all_page_debug_keys_are_covered():
    # keys must match the sm.checkbox("Debug Mode", ...) keys in each page module
    assert set(DEBUG_MODE_FLAGS) == {
        "debug_mode",
        "debug_mode_preproc",
        "seg_debug_mode",
        "feat_debug",
        "track_debug",
    }


def test_verbose_by_default_on_first_render():
    state: dict = {}
    assert resolve_console_debug(state) is True  # debug_mode defaults on
    # snapshot + global flag are seeded for subsequent last-writer-wins diffs
    assert "_debug_mode_snapshot" in state


@pytest.mark.parametrize("page_key", ["debug_mode_preproc", "seg_debug_mode", "feat_debug", "track_debug"])
def test_checking_any_page_box_turns_verbose(page_key):
    state: dict = dict.fromkeys(DEBUG_MODE_FLAGS, False)  # everything off
    resolve_console_debug(state)  # seed snapshot (global -> False after first pass)
    assert resolve_console_debug(state) is False  # stable: all off
    state[page_key] = True  # user checks this page's box
    assert resolve_console_debug(state) is True  # last writer -> verbose


def test_last_writer_wins_unchecking_overrides_other_boxes_on():
    # seg debug ON and staying on; user then UNCHECKS Load Data's debug_mode
    state: dict = dict.fromkeys(DEBUG_MODE_FLAGS, False)
    resolve_console_debug(state)
    state["seg_debug_mode"] = True
    assert resolve_console_debug(state) is True  # seg turned it on
    # now uncheck Load Data's debug_mode (it was on by default earlier? here it's the
    # last writer): toggle debug_mode True->False while seg stays True
    state["debug_mode"] = True
    assert resolve_console_debug(state) is True  # debug_mode on -> verbose
    state["debug_mode"] = False  # user unchecks Load Data debug — LAST writer
    assert resolve_console_debug(state) is False  # quiet, even though seg still True


def test_retoggling_same_box_flips_back():
    state: dict = dict.fromkeys(DEBUG_MODE_FLAGS, False)
    resolve_console_debug(state)
    state["feat_debug"] = True
    assert resolve_console_debug(state) is True
    state["feat_debug"] = False
    assert resolve_console_debug(state) is False

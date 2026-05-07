"""End-to-end regression test reproducing the user's reported scenario:
preprocessing ran on all 41 scenes of a multi-scene file, then only rows
8, 12, 15 were marked selected=True (with TRUE/FALSE strings, as written
by Excel/external editors). The segment/track/features filter must pick
exactly those three scene folders out of 41.
"""

from __future__ import annotations

import pandas as pd
import pytest

from bfs2.utils.scene_selection import coerce_bool_series, get_selected_scene_keys

# Reproduces the user's pasted file_list (multi-scene single file, 41 scenes,
# 3 marked selected=TRUE with uppercase strings from external CSV edit).
USER_PATH = (
    "\\\\allen\\programs\\allencell\\data\\proj0\\f53\\f37\\7f4\\2e7\\2a4\\b5b"
    "\\346\\50d\\44f\\572\\00\\3500007355_20250509_20X_Timelapse.czi"
)
USER_FILE_STEM = "3500007355_20250509_20X_Timelapse"
SELECTED_INDICES = {8, 12, 15}


@pytest.fixture
def user_dataset_df() -> pd.DataFrame:
    """41-row DataFrame mimicking the user's filelist after Excel edit."""
    rows = []
    for idx in range(41):
        rows.append(
            {
                "path": USER_PATH,
                "scene_index": idx,
                "valid": "TRUE",
                "selected": "TRUE" if idx in SELECTED_INDICES else "FALSE",
                "scenes": f"P{idx}-X",
                "tp_start": 1,
                "tp_end": 97,
                "channels": "all",
            }
        )
    return pd.DataFrame(rows)


@pytest.mark.unit
def test_user_scenario_string_true_false_filters_correctly(user_dataset_df):
    """Bug #4 from the fix: bool('FALSE') == True with the old code.
    coerce_bool_series must reject 'FALSE' strings."""
    selected_mask = coerce_bool_series(user_dataset_df["selected"])
    selected_indices = set(user_dataset_df.loc[selected_mask, "scene_index"].tolist())
    assert selected_indices == SELECTED_INDICES, (
        f"Expected only rows {SELECTED_INDICES} to be selected, got {selected_indices}. "
        "If this fails with all 41 rows present, the bool('FALSE')==True regression is back."
    )


@pytest.mark.unit
def test_user_scenario_get_selected_scene_keys(user_dataset_df):
    """End-to-end: feeding the user's exact CSV shape into the helper produces
    exactly the three scene-folder keys segmentation should keep."""
    keys = get_selected_scene_keys(user_dataset_df)
    expected = {f"{USER_FILE_STEM}_S{i}" for i in SELECTED_INDICES}
    assert keys == expected


@pytest.mark.unit
def test_user_scenario_segment_filter_picks_three_of_41_folders(tmp_path, user_dataset_df):
    """Reproduce the exact list comprehension segment.py uses to filter
    scene folders. With 41 folders on disk and 3 selected rows, the
    filter must return exactly those 3 folders."""
    # Simulate scene folders that preprocessing would have created
    scene_folders = []
    for idx in range(41):
        folder = tmp_path / f"{USER_FILE_STEM}_S{idx}"
        folder.mkdir()
        scene_folders.append(folder)

    selected_keys = get_selected_scene_keys(user_dataset_df)
    assert selected_keys is not None
    assert len(selected_keys) == 3

    # This is the exact pattern segment.py:run_segmentation_action uses
    filtered = [sf for sf in scene_folders if sf.name in selected_keys]

    assert len(filtered) == 3, f"Expected 3 of 41 folders kept, got {len(filtered)}"
    kept_names = {f.name for f in filtered}
    assert kept_names == {f"{USER_FILE_STEM}_S{i}" for i in SELECTED_INDICES}


@pytest.mark.unit
def test_user_scenario_no_selected_returns_empty_set(user_dataset_df):
    """Edge case: if user unchecks every row, helper returns empty set
    (not None) so callers know to hard-stop instead of processing all."""
    user_dataset_df["selected"] = "FALSE"
    keys = get_selected_scene_keys(user_dataset_df)
    assert keys == set()
    assert keys is not None  # explicit "process nothing"


@pytest.mark.unit
def test_user_scenario_after_ui_writes_back_python_bools(user_dataset_df):
    """After the user clicks UI checkboxes, coerce_bool_series stores
    proper Python bools. Subsequent .to_csv() round-trip writes 'True'/
    'False' (capitalized). Ensure that variant also parses correctly."""
    user_dataset_df["selected"] = coerce_bool_series(user_dataset_df["selected"])
    # Now write to CSV and read back (mimics the UI persistence cycle)
    csv_text = user_dataset_df.to_csv(index=False)
    from io import StringIO

    df_reloaded = pd.read_csv(StringIO(csv_text))
    keys = get_selected_scene_keys(df_reloaded)
    expected = {f"{USER_FILE_STEM}_S{i}" for i in SELECTED_INDICES}
    assert keys == expected, (
        "Round-trip through the UI's to_csv/read_csv pipeline must preserve "
        "the selected set. If this fails, the persistence cycle is broken."
    )

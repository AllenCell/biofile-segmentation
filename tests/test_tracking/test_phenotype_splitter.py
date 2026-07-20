"""Unit tests for bfs2.tracking.phenotype_splitter."""

from __future__ import annotations

import pandas as pd
import pytest

from bfs2.tracking.phenotype_splitter import get_track_phenotype_sequence


@pytest.mark.unit
def test_get_track_phenotype_sequence_duplicate_timepoints_keeps_first_deterministically():
    """Duplicate (object_id, timepoint) rows resolve deterministically via keep='first'.

    Before the fix, ``dict(zip(...))`` silently kept the *last* duplicate, so the
    chosen prediction depended on row order in a non-obvious way. After the fix the
    rule is explicit: the first occurrence in row order wins, and re-running on the
    same frame always yields the same sequence.
    """
    df = pd.DataFrame(
        [
            {"object_id": 1, "timepoint": 0, "predicted_class": "interphase"},
            # Two predictions for the same timepoint -> ambiguous duplicate.
            {"object_id": 1, "timepoint": 1, "predicted_class": "mitotic"},
            {"object_id": 1, "timepoint": 1, "predicted_class": "interphase"},
        ]
    )

    timepoints = [0, 1]
    seq = get_track_phenotype_sequence(1, df, timepoints)

    # keep="first": the first row for tp=1 ("mitotic") wins, not the last.
    assert seq == ["interphase", "mitotic"]
    # Idempotent: same frame -> same result.
    assert get_track_phenotype_sequence(1, df, timepoints) == seq

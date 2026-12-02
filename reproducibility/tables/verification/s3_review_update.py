"""Table S3 tier-2 check for the three baseline rows (BFS original, BFS rerun, HOCT).

Recomputes `review_update_2026-10-21/` with the figures repo's own library
(load_tables -> completed_review_tables -> joint_review_tables -> corrected_comparison,
exactly as tests/test_lattice_rerun_review.py does) and compares every returned table with the
frozen CSV of the same name, cell by cell after both are written with pandas' to_csv.

Run from the figures repo root:
    CUDA_VISIBLE_DEVICES="" uv run --frozen python <this file>
"""

import io
import sys
from pathlib import Path

import pandas as pd

from bfs_figures.library.completed_hoct_review import joint_review_tables
from bfs_figures.library.completed_lattice_review import completed_review_tables
from bfs_figures.library.lattice_rerun_review import corrected_comparison
from bfs_figures.library.lattice_tracking import load_tables

frozen_dir = Path("data/lattice_tracking_2026-10-06/review_update_2026-10-21")
census, checks, _, accounting, _ = load_tables()
census, accounting, reviewed = completed_review_tables(census, accounting)
_, _, joint = joint_review_tables(census, accounting, reviewed, checks)
tables = corrected_comparison(joint, reviewed)
bad = 0
for name, frame in tables.items():
    path = frozen_dir / f"{name}.csv"
    frozen = pd.read_csv(path, keep_default_na=False)
    recomputed = pd.read_csv(io.StringIO(frame.to_csv(index=False)), keep_default_na=False)
    same_bytes = frame.to_csv(index=False).encode() == path.read_bytes()
    try:
        pd.testing.assert_frame_equal(recomputed, frozen, check_dtype=False)
        equal = True
    except AssertionError as error:
        equal = False
        print(f"  {name}: {str(error)[:300]}")
    bad += not equal
    print(f"{name}: {len(frame)} rows, values equal={equal}, bytes equal={same_bytes}")
balance = tables["comparison_population_balance"].set_index("tracker")
print(
    balance[
        [
            "initial_cells",
            "predicted_divisions",
            "later_starts_without_parent",
            "ends_without_children",
            "final_cells",
            "track_ids",
            "object_frame_observations",
        ]
    ]
)
sys.exit(1 if bad else 0)

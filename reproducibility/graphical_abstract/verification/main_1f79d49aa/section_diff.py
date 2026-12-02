"""Compare the low-power Figure 3 section asset the abstract draws, at two bfs-paper-figures refs (numpy, read only).

Prints which of the 72 arrays are equal and the label count of each label plane of section 3 (z = 190, the plane the
abstract draws). Images and the historical comparison planes are unchanged by the republish; the predicted planes
are not.

usage (from a bfs-paper-figures clone, with any Python that has numpy):
    python -I section_diff.py <clone> <old ref> <new ref>
"""

import io
import subprocess
import sys

import numpy as np

clone, old, new = sys.argv[1:4]
path = "data/figure3_matched_review/low_sections.npz"


def load(ref):
    raw = subprocess.run(["git", "-C", clone, "show", f"{ref}:{path}"], capture_output=True, check=True).stdout
    return np.load(io.BytesIO(raw))


a, b = load(old), load(new)
assert a.files == b.files
equal = [k for k in a.files if np.array_equal(a[k], b[k])]
print(f"{path}: {len(a.files)} arrays; equal at {old} and {new}: {len(equal)}; different: {len(a.files) - len(equal)}")
print("equal: " + ", ".join(equal))
for k in ("raw_pred_3_xy", "restored_pred_3_xy", "new_cpdino_3_xy", "comparison_3_xy"):
    if k in a.files:
        print(f"{k}: labels {len(np.unique(a[k])) - 1} at {old}, {len(np.unique(b[k])) - 1} at {new}")

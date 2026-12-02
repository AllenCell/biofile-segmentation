"""Freeze the curated-check truth of `truth/g_score_source.txt` into `truth/curated_checks.json`.

The original scorer (work/combined/g_score.py, copied verbatim as truth/g_score_source.txt) holds
its REAL / FALSE / BEADS / SAME_ID rows as voxel literals, but resolves the 17 follow-up checks at
run time from two historical tracking runs on F: (testing/REVIEW2_FULL and FOLLOWUP3_FULL). This
script reads those two runs ONCE (read-only) and writes every position the follow-up checks use,
so scoring never needs F: again. Positions are stored exactly (JSON float repr round-trips).

    python score/freeze_truth.py [--testing-dir /mnt/f/.../testing] [--out truth/curated_checks.json]
"""

import argparse
import ast
import json
import sys as _sys
from pathlib import Path

import numpy as np

_sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
import repro_settings  # noqa: E402  (the archive copy of a recorded workstation path)

# F:\\Lattice_20260626_AICS61_H2B_2.34_3.13\\testing, where the VAST archive files it
TESTING = repro_settings.resolve("/mnt/f/Lattice_20260626_AICS61_H2B_2.34_3.13/testing")

HERE = Path(__file__).resolve().parent.parent
V = 0.14499219272808386

# The follow-up checks exactly as written in g_score.followup_checks(), as data:
# ("divides", label, tp, (src, track, src_tp), want) and ("same", label, a, (src, track, tp), b, (src, track, tp)).
FOLLOWUP = [
    ("divides", "137 divides at T200", 200, ("old", 137, 199), True),
    ("same", "137's bead-fused daughter carries on as 343 at T202", 200, ("old", 137, 200), 202, ("old", 343, 202)),
    ("same", "96 keeps its id when the bead leaves it at T232", 231, ("old", 96, 231), 232, ("old", 439, 232)),
    ("divides", "432 divides at T237", 237, ("old", 439, 236), True),
    ("divides", "136 divides at T210 (real)", 210, ("old", 136, 209), True),
    ("divides", "364@T214 is NOT a division (bead off)", 214, ("old", 364, 213), False),
    ("same", "364 carries on as 371", 213, ("old", 364, 213), 215, ("old", 371, 215)),
    ("divides", "371@T242 is NOT a division (bead off)", 242, ("old", 371, 241), False),
    ("same", "371 carries on as 452", 241, ("old", 371, 241), 243, ("old", 452, 243)),
    ("same", "134 keeps its id through T137-138 merge", 136, ("old", 134, 136), 139, ("old", 185, 139)),
    ("divides", "debris 282 at T191 is NOT a division", 191, ("old", 282, 190), False),
    ("divides", "debris 60 at T205 is NOT a division", 205, ("old", 60, 204), False),
    ("same", "T175: 131 continues as 258's object", 174, ("p3", 131, 174), 176, ("p3", 258, 176)),
    ("same", "T175: 122 continues as 256's object", 174, ("p3", 122, 174), 176, ("p3", 256, 176)),
    ("same", "T226: 123 continues", 224, ("p3", 123, 224), 227, ("p3", 123, 227)),
    ("same", "T285: 479 continues through re-separation", 284, ("p3", 479, 284), 285, ("p3", 488, 285)),
    ("divides", "T285: 479 is NOT a division", 285, ("p3", 479, 284), False),
]
SOURCES = {"old": "REVIEW2_FULL", "p3": "FOLLOWUP3_FULL"}


def literal_rows(source, name):
    """Parse one list assignment of the scorer; vox(z, y, x) calls become [z, y, x] voxel lists."""
    node = next(
        n.value
        for n in ast.parse(source).body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)
    )
    rows = []
    for item in node.elts:
        row = []
        for el in item.elts:
            if isinstance(el, ast.Call) and getattr(el.func, "id", "") == "vox":
                row.append([ast.literal_eval(a) for a in el.args])
            else:
                row.append(ast.literal_eval(el))
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--testing-dir", type=Path, default=TESTING)
    ap.add_argument("--scorer", type=Path, default=HERE / "truth" / "g_score_source.txt")
    ap.add_argument("--out", type=Path, default=HERE / "truth" / "curated_checks.json")
    a = ap.parse_args()
    source = a.scorer.read_text()
    runs = {}
    for key, name in SOURCES.items():
        raw = json.loads((a.testing_dir / name / "stitched_with_metadata_S0" / "tracking_data.json").read_text())[
            "tracks"
        ]
        runs[key] = {int(t): v for t, v in raw.items()}

    def pos(ref):
        src, track, tp = ref
        d = next(d for d in runs[src][track] if int(d["timepoint"]) == tp)
        return (np.asarray(d["centroid"], float) * V).tolist()

    followup = []
    for spec in FOLLOWUP:
        if spec[0] == "divides":
            _, label, tp, ref, want = spec
            followup.append(dict(kind="divides", label=label, tp=tp, pos_um=pos(ref), want=want, source=list(ref)))
        else:
            _, label, ta, ra, tb, rb = spec
            followup.append(
                dict(
                    kind="same",
                    label=label,
                    a=ta,
                    pos_a_um=pos(ra),
                    b=tb,
                    pos_b_um=pos(rb),
                    r=4.0,
                    source=[list(ra), list(rb)],
                )
            )
    out = dict(
        voxel_um=V,
        provenance=dict(
            scorer=str(a.scorer.name),
            followup_sources={
                k: str(a.testing_dir / v / "stitched_with_metadata_S0" / "tracking_data.json")
                for k, v in SOURCES.items()
            },
            note="REAL/FALSE/BEADS/SAME_ID copied from the scorer literals (voxel z,y,x); follow-up positions in um.",
        ),
        real=literal_rows(source, "REAL"),
        false=literal_rows(source, "FALSE"),
        beads=literal_rows(source, "BEADS"),
        same_id=literal_rows(source, "SAME_ID"),
        followup=followup,
    )
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(
        f"wrote {a.out}: real={len(out['real'])} false={len(out['false'])} beads={len(out['beads'])} "
        f"same_id={len(out['same_id'])} followup={len(followup)}"
    )


if __name__ == "__main__":
    main()

"""Write the curation chain's per-step input files from liberali_curation_annotations.csv.

    python explode_annotations.py --out DIR [--csv liberali_curation_annotations.csv] [--check SOURCE_SHA256.txt]

liberali_curation_annotations.csv holds every curation decision, one row per decision (see README.md). The chain's
scripts read the decisions in the layout the review tools and the original analysis wrote them. This step rebuilds
that layout: every row with an ``input_file`` goes to ``DIR/<input_file>`` at position ``input_row``, with the
columns of that file in their original order. A row without an ``input_file`` is a record that no step reads, such
as a chat message, a scope statement or a comment.

The writer is deterministic. Fields are quoted only when they contain a comma, a quote or a line break, except for
the columns listed in ALWAYS_QUOTED, which the hand-written original quoted throughout. Line endings are LF.
``--check`` compares each file written against the LF hashes recorded in SOURCE_SHA256.txt and exits non-zero on
any difference. The written files are then byte-identical to the reviewer's and Claude's original files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

ANSWERS = [
    ("kind", "decision"),
    ("orphan", "track"),
    ("parent", "parent"),
    ("t", "frame"),
    ("confidence", "confidence"),
    ("note", "comment"),
    ("rank_chosen", "rank_chosen"),
    ("saved_at", "saved_at"),
]
NOTES = [("orphan", "track"), ("note", "comment")]
FLAGS = [
    ("t", "frame"),
    ("track", "track"),
    ("flag", "flag"),
    ("group", "group"),
    ("note", "comment"),
    ("saved_at", "saved_at"),
]
# input file (relative to sweeps/seg/) -> [(column in that file, column of the annotations CSV)]
SCHEMA: dict[str, list[tuple[str, str]]] = {
    "H4_minv100/lineage_edits/edits.csv": [
        ("kind", "decision"),
        ("orphan", "track"),
        ("parent", "parent"),
        ("t", "frame"),
        ("confidence", "confidence"),
        ("note", "comment"),
        ("t_end", "t_end"),
    ],
    "H4_minv100/lineage_edits/progenitor_graft.csv": [
        ("node", "graft_node"),
        ("frame", "frame"),
        ("mask_label", "mask_label"),
        ("parent_node", "graft_parent"),
    ],
    "M5_mitofix/lineage_edits/review/queue_answers.csv": ANSWERS,
    "M5_mitofix/lineage_edits/review/queue_notes.csv": NOTES,
    "M5_mitofix/lineage_edits/review/seg_flags.csv": FLAGS,
    "B2_bfs_mitotic_group/lineage_edits/review/queue_answers.csv": ANSWERS,
    "B2_bfs_mitotic_group/lineage_edits/review/queue_notes.csv": NOTES,
    "B2_bfs_mitotic_group/lineage_edits/review/seg_flags.csv": FLAGS,
    "B2_bfs_mitotic_group/lineage_edits/review/answer_overrides.csv": [
        ("kind", "decision"),
        ("orphan", "track"),
        ("parent", "parent"),
        ("t", "frame"),
        ("reason", "comment"),
    ],
    "B2_bfs_mitotic_group/lineage_edits/review/queue_origins_answers.csv": ANSWERS,
    "B2_bfs_mitotic_group/lineage_edits/review/queue_origins_notes.csv": NOTES,
    "B2_bfs_mitotic_group/lineage_edits/review/queue_origins2_answers.csv": ANSWERS,
    "B2_bfs_mitotic_group/lineage_edits/review/queue_origins2_notes.csv": NOTES,
    "B2_bfs_mitotic_group/lineage_edits/open_point_edits.csv": [
        ("step", "input_row"),
        ("question", "question_id"),
        ("op", "decision"),
        ("track", "track"),
        ("to", "to"),
        ("t0", "t0"),
        ("t1", "t1"),
        ("absorbed_into", "absorbed_into"),
        ("why", "why"),
    ],
}
ALWAYS_QUOTED = {"B2_bfs_mitotic_group/lineage_edits/review/answer_overrides.csv": {"reason"}}


def field(value: str, force: bool) -> str:
    if force or any(c in value for c in ',"\n\r'):
        return '"' + value.replace('"', '""') + '"'
    return value


def explode(annotations: Path, out: Path) -> list[Path]:
    with open(annotations, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    unknown = {r["input_file"] for r in rows if r["input_file"]} - set(SCHEMA)
    if unknown:
        sys.exit(f"annotations name input files with no schema: {sorted(unknown)}")
    written = []
    for name, cols in SCHEMA.items():
        mine = sorted((r for r in rows if r["input_file"] == name), key=lambda r: int(r["input_row"]))
        if not mine:
            continue
        rows_at = [int(r["input_row"]) for r in mine]
        if rows_at != list(range(1, len(mine) + 1)):
            sys.exit(f"{name}: input_row must run 1..{len(mine)} without gaps or repeats, got {rows_at}")
        quoted = ALWAYS_QUOTED.get(name, set())
        lines = [",".join(c for c, _ in cols)]
        lines += [",".join(field(r[u], c in quoted) for c, u in cols) for r in mine]
        p = out / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
        written.append(p)
    return written


def check(out: Path, written: list[Path], hashes: Path) -> bool:
    want = {}
    for line in hashes.read_text().splitlines():
        if line.startswith("lf "):
            _, digest, name = line.split(maxsplit=2)
            want[name] = digest
    ok = True
    for p in written:
        name = str(p.relative_to(out))
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        good = want.get(name) == got
        ok &= good
        print(
            f"  {'OK  ' if good else 'FAIL'} {name}"
            + ("" if good else f" (got {got[:16]}, want {want.get(name, 'none')[:16]})")
        )
    missing = set(want) - {str(p.relative_to(out)) for p in written}
    for name in sorted(missing):
        ok = False
        print(f"  FAIL {name} (not written)")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="folder to write <input_file> paths under")
    ap.add_argument("--csv", type=Path, default=HERE / "liberali_curation_annotations.csv")
    ap.add_argument("--check", type=Path, help="SOURCE_SHA256.txt: verify every written file against its LF hash")
    a = ap.parse_args()
    written = explode(a.csv, a.out)
    print(f"wrote {len(written)} input files from {a.csv.name} under {a.out}")
    if a.check and not check(a.out, written, a.check):
        sys.exit("exploded files differ from the recorded originals")


if __name__ == "__main__":
    main()

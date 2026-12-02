"""Carry queue answers, segmentation flags and comments from one run's review folder to another's.

    python transfer_answers.py <from run> <to run>     (e.g. sweeps/seg/M5_mitofix sweeps/seg/B2_bfs_mitotic_group)

Track ids differ between runs, so every id is mapped at the frame it refers to, by mask overlap: the
target run's object holding most (>= half) of the source object. The orphan is mapped at its first
frame; a cont parent at its last frame before the orphan, a child parent at the frame before; fragment
and merge pieces at the frame they were marked. Rows that already exist in the target are kept, and a
row is never written twice. Anything that cannot be mapped is reported and left out.
"""

import os
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

ROOT = Path(os.environ.get("CURATION_ROOT") or Path(__file__).resolve().parents[1])  # work root: $CURATION_ROOT, else the folder above this script
SRC, DST = ROOT / sys.argv[1], ROOT / sys.argv[2]
POS = "tracked/FixedOffsetCorrected_Crop_3d_flows_tracked/fused.ome_S0"


def masks(run: Path, t: int) -> np.ndarray:
    return tifffile.imread(run / POS / f"fused.ome_S0_C0_T{t:04d}_tracked.tif")


def mapper():
    cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def to_dst(t: int, tid: int) -> int | None:
        if t not in cache:
            if not all((r / POS / f"fused.ome_S0_C0_T{t:04d}_tracked.tif").exists() for r in (SRC, DST)):
                return None  # a frame one of the runs did not track (e.g. past the target run's last frame)
            cache[t] = (masks(SRC, t), masks(DST, t))
        a, b = cache[t]
        sel = b[a == tid]
        if not sel.size:
            return None
        ids, k = np.unique(sel, return_counts=True)
        j = int(np.argmax(k))
        return int(ids[j]) if ids[j] and k[j] >= 0.5 * sel.size else None

    return to_dst


def remap_text(text: str, t: int, to_dst) -> str:
    """Track ids written in a comment, translated at frame t: 'partial 547' -> 'partial 617 (was 547)'."""

    def one(m: re.Match) -> str:
        new = to_dst(t, int(m.group(0)))
        return f"{new} (was {m.group(0)})" if new is not None and str(new) != m.group(0) else m.group(0)

    return re.sub(r"(?<![T\d])\d{2,5}(?!\d)", one, text)


def frames_of(run: Path) -> dict[int, list[int]]:
    tr = json.load(open(run / POS / "tracking_data.json"))["tracks"]
    return {int(k): sorted(int(d["timepoint"]) for d in v) for k, v in tr.items()}


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, dtype=str) if path.exists() else pd.DataFrame()


def write(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


if __name__ == "__main__":
    to_dst = mapper()
    src_frames = frames_of(SRC)
    srev, drev = SRC / "lineage_edits/review", DST / "lineage_edits/review"
    stamp = f"from {SRC.name} {datetime.now().isoformat(timespec='minutes')}"
    problems: list[str] = []
    orphan_map: dict[int, int] = {}

    answers = read(srev / "queue_answers.csv")
    out = []
    for r in answers.itertuples():
        o, t = int(r.orphan), int(r.t)
        no = to_dst(t, o)
        if no is None:
            problems.append(f"answer for orphan {o} at T{t}: no matching object in {DST.name}")
            continue
        orphan_map[o] = no
        parents = []
        for p in str(r.parent).split():
            p = int(p)
            if r.kind == "fragment":
                pt = t
            elif r.kind == "cont":
                before = [s for s in src_frames.get(p, []) if s < t]
                pt = before[-1] if before else t
            else:
                pt = t - 1
            np_ = to_dst(pt, p)
            if np_ is None:
                problems.append(f"answer {r.kind} {o}<-{p}: parent at T{pt} has no matching object")
            else:
                parents.append(str(np_))
        row = r._asdict()
        row.pop("Index")
        row.update(
            orphan=str(no),
            parent=" ".join(parents),
            note=(remap_text(row["note"], t, to_dst) + f" [{stamp}: {o}<-{r.parent}]").strip(),
        )
        out.append(row)
    if out:
        cur = read(drev / "queue_answers.csv")
        new = pd.DataFrame(out)
        keep = cur[~cur["orphan"].isin(new["orphan"])] if len(cur) else cur
        write(pd.concat([keep, new], ignore_index=True), drev / "queue_answers.csv")

    flags = read(srev / "seg_flags.csv")
    fout = []
    for r in flags.itertuples():
        t, tid = int(r.t), int(r.track)
        nt = to_dst(t, tid)
        if nt is None:
            problems.append(f"flag {r.flag} on {tid} at T{t}: no matching object")
            continue
        row = r._asdict()
        row.pop("Index")
        group = str(row.get("group", ""))
        if group:
            o = int(group.split("orphan")[1])
            group = f"T{t}-orphan{orphan_map.get(o, to_dst(t, o) or o)}"
        row.update(track=str(nt), group=group, note=remap_text(str(row.get("note", "")), t, to_dst))
        fout.append(row)
    if fout:
        cur = read(drev / "seg_flags.csv")
        new = pd.DataFrame(fout)
        both = pd.concat([cur, new], ignore_index=True) if len(cur) else new
        write(both.drop_duplicates(["t", "track", "flag", "group"], keep="last"), drev / "seg_flags.csv")

    notes = read(srev / "queue_notes.csv")
    nout = []
    for r in notes.itertuples():
        o = int(r.orphan)
        no = orphan_map.get(o)
        if no is None:
            first = src_frames.get(o, [None])[0]
            no = to_dst(first, o) if first is not None else None
        if no is None:
            problems.append(f"comment on orphan {o}: no matching object")
            continue
        at = next(
            (int(f.t) for f in flags.itertuples() if str(f.group).endswith(f"orphan{o}")), src_frames.get(o, [0])[0]
        )
        nout.append(dict(orphan=str(no), note=remap_text(str(r.note), at, to_dst)))
    if nout:
        cur = read(drev / "queue_notes.csv")
        new = pd.DataFrame(nout)
        keep = cur[~cur["orphan"].isin(new["orphan"])] if len(cur) else cur
        write(pd.concat([keep, new], ignore_index=True), drev / "queue_notes.csv")

    # answers read from the reviewer's comments (answer_overrides.csv), mapped the same way as the answers
    ov = read(srev / "answer_overrides.csv")
    oout = []
    for r in ov.itertuples():
        o, t, p = int(r.orphan), int(r.t), int(r.parent)
        no = to_dst(t, o)
        np_ = to_dst(t if r.kind in ("fragment", "cont") else t - 1, p) or to_dst(t, p)
        if no is None or np_ is None:
            problems.append(f"override {r.kind} {o}<-{p} at T{t}: no matching object")
            continue
        oout.append(
            dict(kind=r.kind, orphan=str(no), parent=str(np_), t=str(t), reason=f"{r.reason} [{stamp}: {o}<-{p}]")
        )
    if oout:
        cur = read(drev / "answer_overrides.csv")
        new = pd.DataFrame(oout)
        keep = cur[~cur["orphan"].isin(new["orphan"])] if len(cur) else cur
        write(pd.concat([keep, new], ignore_index=True), drev / "answer_overrides.csv")
    print(f"overrides {len(oout)}/{len(ov)}")

    print(
        f"answers {len(out)}/{len(answers)}, flags {len(fout)}/{len(flags)}, comments {len(nout)}/{len(notes)} carried to {DST.name}"
    )
    print("orphan ids:", orphan_map)
    for p in problems:
        print("NOT carried:", p)

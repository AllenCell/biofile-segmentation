"""Re-size chosen rows of ../datasets.csv in place, after the folders they name were written.

    python3 refresh_rows.py <dataset_id> [<dataset_id> ...]

build_datasets.py sizes every row from the full drive listings, which take hours to take again. This walks only
the named rows' folders (os.walk, links never followed), rewrites their file lists, and updates size_bytes,
file_count, symlinks, unique_bytes, hardlinked_files and status, plus figures and source_of_record from the spec.
A local row that is new in datasets_spec.py is added after the row before it in the spec, with build_datasets.py's
parent and copy-root rules. totals.tsv is adjusted by each copy root's size change. Every other row and file is
left as it was.
"""

import csv
import datetime as dt
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_datasets as bd  # noqa: E402

ids = sys.argv[1:]
spec_list = bd.load_spec(str(HERE / "datasets_spec.py"))
spec = {d["dataset_id"]: d for d in spec_list}
csv_path = HERE.parent / "datasets.csv"
rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
by_id = {r["dataset_id"]: r for r in rows}
new_roots: dict[str, int] = {}
local = [o for o in spec_list if o.get("kind", "local") == "local" and not o.get("glob")]


def parent_of(o):  # build_datasets.main(): an explicit parent, else the nearest local row containing the path
    if o.get("parent") is not None:
        return spec.get(o["parent"])
    inside = [x for x in local if x is not o and o["path"].startswith(x["path"].rstrip("/") + "/")]
    return max(inside, key=lambda x: len(x["path"]), default=None)


for did in ids:
    if did in by_id:
        continue
    d = spec[did]
    assert d.get("kind", "local") == "local" and not d.get("glob"), f"{did}: only plain local rows can be added here"
    parent = parent_of(d)
    chain, p = [], parent
    while p:
        chain.append(p)
        p = parent_of(p)
    new = dict.fromkeys(bd.COLUMNS, "")
    new.update(
        dataset_id=did,
        figures=d["figures"],
        role=d["role"],
        windows_path=bd.windows_path(d["path"], "local"),
        wsl_path=d["path"],
        host=bd.host_of(d["path"], "local"),
        size_bytes="0",
        unique_bytes="0",
        source_of_record=d["source"],
        copy_needed=d["copy_needed"],
        notes=d.get("notes", ""),
        parent_dataset_id=parent["dataset_id"] if parent else "",
        copy_root="yes" if d["copy_needed"] == "yes" and not any(a["copy_needed"] == "yes" for a in chain) else "no",
        copy_reason=d["why"],
    )
    before = spec_list[spec_list.index(d) - 1]["dataset_id"]
    rows.insert(rows.index(by_id[before]) + 1 if before in by_id else len(rows), new)
    by_id[did] = new
    if new["copy_root"] == "yes":
        new_roots[new["host"]] = new_roots.get(new["host"], 0) + 1
today = dt.date.today().isoformat()
delta: dict[str, tuple[int, int]] = {}
for did in ids:
    d, r = spec[did], by_id[did]
    path = d["path"]
    entries = bd.direct_walk(path)
    multi = bd.DIRECT_MULTI.get(path, {})
    files = [e for e in entries if e[0] == "f"]
    size = sum(e[1] for e in files)
    seen = {multi[e[3]]: e[1] for e in files if e[3] in multi}
    unique = sum(e[1] for e in files if e[3] not in multi) + sum(seen.values())
    bd.write_filelist(HERE / "filelists" / f"{did}.tsv.gz", entries)
    if r["copy_root"] == "yes":
        old_size, old_unique = int(r["size_bytes"] or 0), int(r["unique_bytes"] or r["size_bytes"] or 0)
        a, b = delta.get(r["host"], (0, 0))
        delta[r["host"]] = (a + size - old_size, b + unique - old_unique)
    r.update(
        size_bytes=str(size),
        file_count=str(len(files)),
        symlinks=str(sum(1 for e in entries if e[0] == "l")),
        unique_bytes=str(unique),
        hardlinked_files=str(sum(1 for e in files if e[3] in multi)),
        status=f"present (re-walked {today}, after the run finished)",
        figures=d["figures"],
        source_of_record=d["source"],
    )
    if "file list" not in r["sha256_or_manifest"]:
        r["sha256_or_manifest"] = f"datasets_verification/filelists/{did}.tsv.gz (file list + sizes)"
    print(f"{did}: {size} B, {len(files)} files")

with open(csv_path, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=bd.COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)

tot_path = HERE / "totals.tsv"
tot = list(csv.reader(open(tot_path, newline="", encoding="utf-8"), delimiter="\t"))
for t in tot[1:]:
    if t[0] in delta:
        t[2] = str(int(t[2]) + delta[t[0]][0])
        t[3] = str(int(t[3]) + delta[t[0]][1])
    t[1] = str(int(t[1]) + new_roots.get(t[0], 0))
with open(tot_path, "w", newline="", encoding="utf-8") as fh:
    csv.writer(fh, delimiter="\t", lineterminator="\n").writerows(tot)
assert all(os.path.lexists(spec[i]["path"]) for i in ids)

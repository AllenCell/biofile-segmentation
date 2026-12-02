"""File lists for the Figure 7 dataset rows, in datasets_verification/filelists format.

Columns: path, type (f/d/l), size_bytes, mtime_utc, link_target. Junctions and symlinks are listed as 'l' with
their target and not followed. Windows Python, because WSL does not mount E: here.
python walk_fig7_roots.py <filelists_dir>
"""

import gzip
import os
import sys
import time
from pathlib import Path

ROOTS = {
    "F_labelfree_8816_3d_boundingbox": r"F:\Labelfree_8816_3D_BoundingBox",
    "E_bfs_projects_3500008816": r"E:\bfs_projects\3500008816",
    "D_classifier_annotations_8816": r"D:\classifier annotations_8816_nikon_mitotic",
    "D_8816_features_rerun_20261106": r"D:\8816_features_rerun_20261106",
    "D_8816_features_rerun_20261107_Fdenoised": r"D:\8816_features_rerun_20261107_Fdenoised",
}
out = Path(sys.argv[1])
utc = lambda t: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))
for name, root in ROOTS.items():
    rows, size, nfiles, links = [], 0, 0, 0
    stack = [root]
    while stack:
        d = stack.pop()
        with os.scandir(d) as it:
            for e in it:
                rel = os.path.relpath(e.path, root).replace("\\", "/")
                if e.is_junction() or e.is_symlink():
                    rows.append((rel, "l", "", "", os.readlink(e.path)))
                    links += 1
                elif e.is_dir():
                    rows.append((rel, "d", "", utc(e.stat().st_mtime), ""))
                    stack.append(e.path)
                else:
                    st = e.stat()
                    rows.append((rel, "f", str(st.st_size), utc(st.st_mtime), ""))
                    size += st.st_size
                    nfiles += 1
    rows.sort()
    with gzip.open(out / f"{name}.tsv.gz", "wt", encoding="utf-8", newline="\n") as f:
        f.write("path\ttype\tsize_bytes\tmtime_utc\tlink_target\n")
        f.writelines("\t".join(r) + "\n" for r in rows)
    print(f"{name}\t{root}\tsize_bytes={size}\tfile_count={nfiles}\tlinks={links}", flush=True)

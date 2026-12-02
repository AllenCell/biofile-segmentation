"""Print the receipt of the abstract's label case, F3-L-S00 cpsam restored, from one or more runs (stdlib, read only).

usage: python3 -I ga_case.py <case folder>/result.json [...]
"""

import json
import sys

for p in sys.argv[1:]:
    r = json.load(open(p))
    c = r["case"]
    print(p)
    print("  tree", r.get("tree_head", "")[:9], "| gpu", r.get("gpu_name"), "| versions", r.get("versions"))
    print("  params", r["params_csv"].rsplit("/", 1)[-1], r["params_csv_sha256"][:16], "| set", r.get("set"))
    print(
        "  published ROI", c["published_roi"], "| ROI with #825 (seg_roi_extend_dim_edges=True)", c["main_roi"],
        "| changed by #825:", c["roi_changed_by_825"],
    )
    print("  published cell.tif", c["published_cell_sha256"][:16], f"({c['published_source']})")
    for k, f in r["files"].items():
        print(f"  {k}: {f['n_objects']} objects, sha256 {f['sha256'][:16]}")

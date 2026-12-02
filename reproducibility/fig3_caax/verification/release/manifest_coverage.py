"""Are the files that Figure 3E/F, the montage and S4 draw listed in the release manifests?

Reads only the figure repository. For every source volume named in
data/figure3_matched_review/metadata.json and alternative_models.json it reports the
release/manifests/files.csv row (checksum status, whether the recorded sha256 equals the
staging hash) and which per-figure tags that row carries. It also counts how many of the
400 scored masks in matched_cpdino/source_masks.json each by-figure manifest lists.

usage: python3 manifest_coverage.py <figrepo>
"""

import csv
import json
import sys
from pathlib import Path

repo = Path(sys.argv[1])
data = repo / "data/figure3_matched_review"
meta = json.loads((data / "metadata.json").read_text())
alt = json.loads((data / "alternative_models.json").read_text())
rows = list(csv.DictReader(open(repo / "release/manifests/files.csv", encoding="utf-8")))
index = {}
for r in rows:
    index[r["source_uri"]] = r
    index[r["local_path"]] = r

need = []
for power, v in meta["powers"].items():
    for key, s in v["metadata"]["sources"].items():
        need.append((power, key, s["path"], s["sha256"]))
for model, per_power in alt["models"].items():
    for power, v in per_power.items():
        for key, s in v["sources"].items():
            need.append((power, f"{model}:{key}", s["path"], s["sha256"]))

missing_tag = {"figure_3": 0, "figure_3_montage": 0, "supp_figure_4": 0}
print("power key status sha256==staging tags(figure_3,montage,supp_figure_4)")
for power, key, path, sha in need:
    r = index.get(path)
    if r is None:
        print(power, key, "ABSENT from files.csv")
        continue
    recorded = r["sha256"] or r["recorded_sha256"]
    tags = r["figures"].split(";")
    flags = []
    for fig in missing_tag:
        drawn = fig == "supp_figure_4" or ":" not in key  # alternative models are S4 only
        if drawn and fig not in tags:
            missing_tag[fig] += 1
        flags.append(fig in tags)
    print(power, key.ljust(26), r["checksum_status"].ljust(27), recorded == sha, flags)
print("drawn source files lacking the per-figure tag:", missing_tag)

masks = set()
sm = json.loads((repo / "data/figure3_reference_options_2026-09-23/matched_cpdino/source_masks.json").read_text())
for v in sm.values():
    masks.add(v["reference_path"])
    masks.update(c["prediction_path"] for c in v["cases"])
for fig in ("figure_3", "figure_3_montage", "supp_figure_4", "figure_3_matched_review"):
    rs = list(csv.DictReader(open(repo / f"release/manifests/by-figure/{fig}.csv", encoding="utf-8")))
    listed = {r["source_uri"] for r in rs} | {r["local_path"] for r in rs}
    print(f"by-figure/{fig}.csv rows {len(rs)}; scored masks listed {len(masks & listed)}/{len(masks)}")

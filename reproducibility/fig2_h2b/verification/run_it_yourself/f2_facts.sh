#!/bin/bash
# Facts behind the Figure 2 preprocessing and "Run it yourself" text (read-only; stdlib python3 + git).
#   BFS=<BFS checkout> bash f2_facts.sh
set -u
H=$(cd "$(dirname "$0")" && pwd); PP=$(cd "$H/../../paper_params" && pwd)
J=/mnt/f/single_tp_3500008568_20260501_25_5/performance_reports/provenance_run/file_list_20260624_163324/provenance_run_20260624_163345_98844736.json
echo "== F2-L preprocessing provenance record"
python3 -I - "$J" <<'PY'
import hashlib, json, sys
p = sys.argv[1]; d = json.load(open(p))
print(hashlib.sha256(open(p, "rb").read()).hexdigest()[:16], d["run_id"], "bfs2", d["bfs2_version"], "commit", d["git_commit"],
      d["started_at"], "->", d["completed_at"], "input", d["request_params"]["input_path"])
PY
C=$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['git_commit'])" "$J")
git -C "${BFS:?set BFS}" merge-base --is-ancestor "$C" origin/main && echo "$C is an ancestor of origin/main ($(git -C "$BFS" rev-parse --short origin/main))"
echo "== F2-H file lists named by the three runs"
for f in file_list_20260325_181524.csv file_paths_20260328_214841.csv; do
  p=/mnt/f/Project_3.13_WinInstaller_allscenes_gui/paths_csv/$f; [ -e "$p" ] && echo "present  $p" || echo "ABSENT   $p"
done
echo "== raw vs restored segmentation pins: rows that differ"
for m in cpsam cpsam_v2 cpdino cpdino-vitb; do
  d=$(diff <(cut -d, -f1,2 "$PP/segmentation/F2_${m}_raw_cellpose.csv") <(cut -d, -f1,2 "$PP/segmentation/F2_${m}_restored_cellpose.csv") \
      | grep '^[<>]' | cut -c3- | cut -d, -f1 | sort -u | tr '\n' ' ')
  echo "$m: $d"
done
echo "== input-source rows of every segmentation pin"
grep -h '^seg_nuclei_input_source,' "$PP"/segmentation/*.csv | sort | uniq -c
echo "== the F2-H ND2 on \\\\allen and on S3 (the Figure 3 list): same FMS path and scene list?"
python3 -I - "$PP/file_lists/F2-H_file_list_20260325_181524.csv" "$PP/../../fig3_caax/paper_params/file_lists/F3-H_file_list_20260325_181524_cloud_nd2path.csv" <<'PY'
import csv, sys
a, b = (list(csv.DictReader(open(p, encoding="utf-8-sig"))) for p in sys.argv[1:3])
tail = lambda p: "/".join(p.replace("\\", "/").split("/")[-12:])
print("allen:", a[0]["path"]); print("s3:   ", b[0]["path"])
print("same last 12 path components:", tail(a[0]["path"]) == tail(b[0]["path"]),
      "| rows", len(a), len(b), "| scene labels equal in", sum(x["scenes"] == y["scenes"] for x, y in zip(a, b)), "rows")
PY

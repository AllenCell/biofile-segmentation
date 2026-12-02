#!/usr/bin/env bash
# Read-only facts the S5 guide cites: source hashes, timestamps, script identity, logs, git history.
# usage: FIGREPO=<bfs-paper-figures checkout> bash facts.sh
set -u
FIG=${FIGREPO:?}
R1=/mnt/f/BFS_membrane_perimeter_review_20261023
R2=/mnt/f/BFS_membrane_perimeter_round2_20261023
BA=/mnt/f/seg_boundary_alignment_score
cd "$FIG" || exit 1
echo "== figrepo head"; git rev-parse HEAD
echo "== perimeter_human provenance sources vs files"
python3 - <<'EOF'
import json, hashlib
from pathlib import Path
p = json.load(open("data/perimeter_human_2026-10-23/provenance.json"))
for k, v in p["sources"].items():
    h = hashlib.sha256(Path(k).read_bytes()).hexdigest()
    print("MATCH" if h == v else "MISMATCH", k, h)
EOF
echo "== frozen vs live annotation sheets and manifests"
sha256sum $R1/ANNOTATE_PERIMETERS.csv reviews/perimeter-validation-2026-10-23/ANNOTATE_PERIMETERS.csv \
  $R2/ANNOTATE_PERIMETERS.csv reviews/perimeter-round2-validation-2026-10-23/ANNOTATE_PERIMETERS.csv \
  $R1/manifest.json reviews/perimeter-validation-2026-10-23/manifest.json $R2/manifest.json \
  $R1/ANNOTATE_PERIMETERS.csv.before-review.bak $R2/ANNOTATE_PERIMETERS.csv.before-review.bak
echo "decompressed round-2 manifest.json.gz: $(gzip -dc reviews/perimeter-round2-validation-2026-10-23/manifest.json.gz | sha256sum)"
ls -l --time-style=full-iso $R1/ANNOTATE_PERIMETERS.csv* $R2/ANNOTATE_PERIMETERS.csv*
echo "crops: round1 $(ls $R1/crops | wc -l), round2 $(ls $R2/crops | wc -l)"
echo "== annotation statuses, timestamps, notes (no annotator column exists)"
python3 - <<'EOF'
import csv
from collections import Counter
for f in ["reviews/perimeter-validation-2026-10-23/ANNOTATE_PERIMETERS.csv",
          "reviews/perimeter-round2-validation-2026-10-23/ANNOTATE_PERIMETERS.csv"]:
    rows = list(csv.DictReader(open(f)))
    ts = sorted(r["shared_updated_utc"] for r in rows if r["shared_updated_utc"])
    print(f, "columns:", list(rows[0]))
    print("  guides", len(rows), dict(Counter(r["shared_status"] for r in rows)),
          "first", ts[0], "last", ts[-1],
          "confidence", dict(Counter(r["shared_confidence"] for r in rows if r["shared_confidence"])),
          "notes", [(r["case_id"], r["notes"]) for r in rows if r["notes"].strip()])
EOF
grep -h frozen_utc reviews/perimeter-validation-2026-10-23/plan.json
echo "== scripts beside the live sheets vs repo scripts/"
for f in membrane_review_data.py perimeter_review.py score_perimeter_review.py view_membrane_review.py; do
  echo "$f repo=$(sha256sum scripts/$f | cut -c1-64) r1=$(sha256sum $R1/$f | cut -c1-64) r2=$(sha256sum $R2/$f | cut -c1-64)"
done
cat $R1/START_PERIMETER_REVIEW.cmd
echo "== git history of human inputs and frozen tables (author = committer of the file, not annotator)"
for f in reviews/perimeter-validation-2026-10-23/ANNOTATE_PERIMETERS.csv reviews/perimeter-round2-validation-2026-10-23/ANNOTATE_PERIMETERS.csv \
         reviews/perimeter-validation-2026-10-23/cell_identity_review.csv data/boundary_alignment_2026-10-15/excluded_objects.csv; do
  echo "$f"; git log --all --format='  %h %an %ci %s' -- "$f" | tail -2
done
sha256sum data/boundary_alignment_2026-10-15/excluded_objects.csv
echo "== frozen 2026-10-15 tables equal commit 4011961 (boundary v2 source checkout)"
for f in figure3/reference_objects.csv.gz figure3/curves.csv excluded_objects.csv; do
  echo "$f 4011961=$(git show 4011961:data/boundary_alignment_2026-10-15/$f | sha256sum | cut -c1-64) head=$(sha256sum data/boundary_alignment_2026-10-15/$f | cut -c1-64)"
done
echo "== metric scripts, manifests, logs on F:"
sha256sum $BA/optimized/boundary_alignment_metric.py $BA/optimized/run_matched_benchmark.py $BA/optimized/run_jobs_v3.sh \
  $BA/optimized/run_offsets_v4.sh $BA/optimized/manifest.json $BA/optimized/manifest_preharmonization.json \
  scripts/boundary_alignment_shift_ceiling.py scripts/boundary_alignment_membrane_cnr.py \
  $BA/matched_benchmark_tables/figure3_shape.csv.gz $BA/matched_benchmark_tables/figure3_preharmonization_best_matches.csv
ls -l --time-style=full-iso $BA/optimized/boundary_alignment_metric.py $BA/matched_benchmark_tables/figure3_shape.csv.gz
ls -l --time-style=long-iso $BA/matched_benchmark_results/F3-H-S00/ | sed -n '2,6p'
cat $BA/matched_benchmark_logs/jobs_v3.log $BA/matched_benchmark_logs/offsets_v4.log
grep -h -m1 -E 'GPU acceleration' $BA/matched_benchmark_logs/v4_A_gpu0.log
echo "== shift ceiling: CSV count per CAAX stack and the hard-coded spacing"
for s in F3-H-S00 F3-H-S07 F3-H-S13 F3-H-S17 F3-L-S00 F3-L-S08 F3-L-S12 F3-L-S18; do
  echo "$s $(ls $BA/matched_benchmark_results_shifts/$s | grep -c _shift)"
done
grep -n '^SPACING' scripts/boundary_alignment_shift_ceiling.py
grep -n -A5 '^SPACING' $BA/optimized/run_matched_benchmark.py
echo "== fonts"
sha256sum /mnt/c/Windows/Fonts/arial.ttf /mnt/c/Windows/Fonts/arialbd.ttf
sha256sum uv.lock
echo "== published build provenance"
python3 - <<'EOF'
import json
for f in ["supp_figure_5", "membrane_perimeter_review"]:
    for v in json.load(open(f"figures/provenance/{f}.json"))["versions"][-3:]:
        print(f, v["version"], v["built_at"], v["figure_repo"], v["bfs"], v["outputs"][".pdf"]["sha256"])
EOF

#!/usr/bin/env bash
# The CPU-only checks behind the README's "Status on BFS main 1f79d49aa (2026-11-12)". Nothing is measured,
# rebuilt or written outside WORK; no GPU is used. Recorded output: runs/main_status_checks_20261112.out.
#   BFS_REPO  a BFS git repository that holds 978553873 and 1f79d49aa (read only: git diff, git archive)
#   BFS_MAIN  a BFS checkout at 1f79d49aa (read only; bfs2 is imported from it with -B, so no bytecode is written)
#   PY        a Python with BFS's dependencies (cp_measure among them)
#   FIGREPO   a bfs-paper-figures clone (read only: git show); FIGREFS the refs whose figures/figure_7.pdf to hash
#   MASKS     a copy of the July mask folder (..._Denoised_Crop_3d_flows), checked against runs/mask_manifest.tsv
#   STAGES    the folder holding the four preprocessed stages (F:\Labelfree_8816_3D_BoundingBox\preprocessed)
#   WORK      an empty scratch folder: bfs2 at 978553873, and a run root of links for request_parity.py
set -euo pipefail
: "${BFS_REPO:?}" "${BFS_MAIN:?}" "${PY:?}" "${FIGREPO:?}" "${FIGREFS:?}" "${MASKS:?}" "${STAGES:?}" "${WORK:?}"
export CUDA_VISIBLE_DEVICES=""
here=$(cd "$(dirname "$0")" && pwd)
guide=$(dirname "$here")
MASKDIR=BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows

echo "== 1. what changed in BFS between the commit that measured the tables and main"
echo "BFS_MAIN at $(git -C "$BFS_MAIN" rev-parse --short=9 HEAD)"
echo "files under bfs2/features, bfs2/io and the Features page changed 978553873..1f79d49aa:"
git -C "$BFS_REPO" diff --stat 978553873 1f79d49aa -- bfs2/features bfs2/io bfs2/ui/streamlit_app/pages/features.py \
  | sed 's/^/   /'
echo "   (end of list)"
echo "every bfs2 file changed 978553873..1f79d49aa:"
git -C "$BFS_REPO" diff --stat 978553873 1f79d49aa -- bfs2 | sed 's/^/   /'

echo
echo "== 2. the pinned feature CSVs (and the two preprocessing/segmentation records) against main's registry"
"$PY" -I -B "$here/registry_keys.py" "$BFS_MAIN" "$guide"/paper_params/features_*.csv \
  "$guide"/paper_params/preprocessing_processing_parameters_20260808_213726.csv \
  "$guide"/paper_params/segmentation_processing_parameters_20260729_085206.csv

echo
echo "== 3. the driver's four FeatureRequests, built on 978553873 and on main from the pinned CSVs"
mkdir -p "$WORK/bfs_978553873" "$WORK/run_root/preprocessed" "$WORK/run_root/segmented" "$WORK/run_root/configs"
git -C "$BFS_REPO" archive 978553873 bfs2 | tar -x -C "$WORK/bfs_978553873"
for st in Raw_Crop BROffsetCorrected_Crop BROffsetCorrected_AttenuationCorrected_Crop \
  BROffsetCorrected_AttenuationCorrected_Denoised_Crop; do
  ln -sfn "$STAGES/$st" "$WORK/run_root/preprocessed/$st"
done
ln -sfn "$MASKS" "$WORK/run_root/segmented/$MASKDIR"
cp "$guide/paper_params/features_denoised_nuclei_cell_20261028_131525.csv" "$WORK/run_root/configs/params_denoised_nuclei_cell.csv"
cp "$guide/paper_params/features_three_stages_nuclei_20261031_113555.csv" "$WORK/run_root/configs/params_three_stages_nuclei.csv"
(cd "$WORK" && "$PY" -I -B "$here/request_parity.py" "$WORK/bfs_978553873" "$WORK/run_root" > requests_978553873.json)
(cd "$WORK" && "$PY" -I -B "$here/request_parity.py" "$BFS_MAIN" "$WORK/run_root" > requests_1f79d49aa.json)
"$PY" -I - "$WORK/requests_978553873.json" "$WORK/requests_1f79d49aa.json" <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:])
print("HAS_CP_MEASURE:", a["HAS_CP_MEASURE"], "(978553873),", b["HAS_CP_MEASURE"], "(main)")
for key in sorted(k for k in b if isinstance(b[k], dict)):
    same = a.get(key) == b[key]
    print(f"{key}: {len(b[key])} fields, raw_dir {b[key]['raw_dir']}, {len(b[key]['compartments'])} compartment(s), "
          f"{'IDENTICAL' if same else 'DIFFER'} to 978553873")
    if not same:
        print("   differing fields:", sorted(f for f in b[key] if a.get(key, {}).get(f) != b[key][f]))
print("other keys that differ:", sorted(k for k in b if not isinstance(b[k], dict) and a.get(k) != b[k]))
PY

echo
echo "== 4. the published Figure 7 at each figures ref"
for ref in $FIGREFS; do
  pdf=$(git -C "$FIGREPO" show "$ref:figures/figure_7.pdf" | sha256sum | cut -c1-64)
  ai=$(git -C "$FIGREPO" show "$ref:figures/figure_7.ai" | sha256sum | cut -c1-64)
  echo "$ref ($(git -C "$FIGREPO" rev-parse --short=7 "$ref")): figure_7.pdf $pdf, .ai $([ "$ai" = "$pdf" ] && echo same || echo "$ai")"
done
echo "expected (tier1/expected.sha256, headline): $(awk '$2 == "headline" {print $1}' "$here/tier1/expected.sha256")"

echo
echo "== 5. the July mask copy against runs/mask_manifest.tsv"
awk -F'\t' 'NR > 1 {n = split($2, a, "\\"); print $5 "  " a[n-1] "/" a[n]}' "$here/runs/mask_manifest.tsv" \
  > "$WORK/mask_manifest.sha256"
(cd "$MASKS" && sha256sum -c --quiet "$WORK/mask_manifest.sha256") \
  && echo "$(wc -l < "$WORK/mask_manifest.sha256") of $(wc -l < "$WORK/mask_manifest.sha256") mask files match"
echo "tif files in the copy: $(find "$MASKS" -name '*.tif' | wc -l)"

echo
echo "== 6. the small recorded inputs (under 1 MB) of runs/input_hashes.tsv, where they are now"
awk -F'\t' 'NR > 1 && $3 < 1000000 {print $1 "\t" $2 "\t" $5}' "$here/runs/input_hashes.tsv" |
  while IFS=$'\t' read -r key path sha; do
    p=$(printf '%s' "$path" | sed -E 's#^([A-Za-z]):#/mnt/\L\1#; s#\\#/#g')
    if [ -f "$p" ]; then
      [ "$(sha256sum "$p" | cut -c1-64)" = "$sha" ] && v=OK || v=DIFFER
    else
      v="not readable here ($path)"
    fi
    echo "$key: $v"
  done
for f in "$guide"/paper_params/*.csv "$guide"/paper_params/file_lists/*.csv "$here/run_features_8816.py"; do
  echo "$(sha256sum "$f" | cut -c1-64)  ${f#"$guide"/}"
done

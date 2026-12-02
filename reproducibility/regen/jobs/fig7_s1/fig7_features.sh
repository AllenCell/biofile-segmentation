# Figure 7, step 3 (reproducibility/fig7_mitotic/README.md#3-features) on Beaker: measure ONE preprocessing stage
# inside the July masks with the guide's own driver, verification/run_features_8816.py, unchanged. `bfs batch`
# cannot run this step (it measures only the stage that matches the mask folder), so the route runs this through
# `beaker_run.py plan --script`. job.sh sets DATA (/data/<run>), JOB (node scratch), PROJ ($JOB/project, the folder
# the job delivers), OUT and CSV (the route's rewritten parameter CSV).
#
# The route uploads, read in place from /data/<run>/inputs/ (never copied to the node):
#   <stage>/          --upload-subset of the stage folder: C0 and C1 of the 263 masked scenes (526 files)
#   <mask folder>/    the 526 July masks (C0 cells, C1 nuclei)
#   run_features_8816.py
# and sets feat_input_source to that one stage (--set), so each route writes one table.
#
# The driver's RUN_ROOT is $JOB/fig7_root: symlinks to the inputs plus configs/<the driver's CSV name>. It is
# outside $PROJ, so the delivered project holds only what the run wrote: features/<stage>_features.csv,
# features/processing_parameters_*.csv (BFS's copy) and performance_reports/. The links are removed at the end;
# job.sh's final `rm -rf $JOB` would remove only the links too, never what they point at.
set -euo pipefail
ROOT="$JOB/fig7_root"
read -r SRC MASKS < <(python - "$CSV" <<'PY'
import csv, json, sys
rows = {r[0]: r[1] for r in csv.reader(open(sys.argv[1], encoding="utf-8-sig")) if len(r) > 1}
src = [s.strip() for s in rows["feat_input_source"].split("|") if s.strip()]
dirs = sorted({m["dir"] for m in json.loads(rows["feat_mask_sets"])})
if len(src) != 1 or len(dirs) != 1 or not src[0].startswith("preprocessed/") or not dirs[0].startswith("segmented/"):
    sys.exit(f"one preprocessed/ source and one segmented/ mask folder expected, got {src} and {dirs}")
print(src[0], dirs[0])
PY
)
stage=${SRC#preprocessed/}
mdir=${MASKS#segmented/}
[ -n "$stage" ] && [ -n "$mdir" ] && [ "$stage" != "$SRC" ] && [ "$mdir" != "$MASKS" ] \
  || { echo "fig7: could not read the stage and the mask folder from $CSV"; exit 4; }
for d in "$DATA/inputs/$stage" "$DATA/inputs/$mdir"; do
  [ -d "$d" ] || { echo "fig7: missing input folder $d"; exit 4; }
done
n_img=$(find "$DATA/inputs/$stage" -name "*_C[01]_T0001.tif" | wc -l)
n_c0=$(find "$DATA/inputs/$mdir" -name "*_C0_T0001_cp_masks.tif" | wc -l)
n_c1=$(find "$DATA/inputs/$mdir" -name "*_C1_T0001_cp_masks.tif" | wc -l)
echo "fig7: stage $stage ($n_img images), masks $mdir ($n_c0 C0 + $n_c1 C1)"
n=${FIG7_EXPECT_SCENES:-263}   # the 263 masked scenes (a local test of this script sets fewer)
[ "$n_img" -eq $((2 * n)) ] && [ "$n_c0" -eq "$n" ] && [ "$n_c1" -eq "$n" ] \
  || { echo "fig7: expected $((2 * n)) images and $n + $n masks"; exit 4; }

# The driver's two configs differ only in their CSV: the denoised stage measures nuclei and cells, the other three
# stages nuclei only. The route's CSV is the right one; it goes under the name the driver reads for that stage.
case $stage in
  *_Denoised_Crop) config=denoised; cfg=params_denoised_nuclei_cell.csv ;;
  *) config=three; cfg=params_three_stages_nuclei.csv ;;
esac
mkdir -p "$ROOT/preprocessed" "$ROOT/segmented" "$ROOT/configs"
ln -sfn "$DATA/inputs/$stage" "$ROOT/preprocessed/$stage"
ln -sfn "$DATA/inputs/$mdir" "$ROOT/segmented/$mdir"
cp "$CSV" "$ROOT/configs/$cfg"
cp "$DATA/inputs/run_features_8816.py" "$JOB/run_features_8816.py"   # a file: the feature workers re-import it
sha256sum "$JOB/run_features_8816.py"
BFS_CHECKOUT=$(python -c 'import bfs2, pathlib; print(pathlib.Path(bfs2.__file__).resolve().parents[1])')
export RUN_ROOT="$ROOT" BFS_CHECKOUT PYTHONPATH="$BFS_CHECKOUT${PYTHONPATH:+:$PYTHONPATH}"
rc=0
python "$JOB/run_features_8816.py" "$config" "$PROJ" || rc=$?   # an absolute output folder: the delivered project
rm -f "$ROOT/preprocessed/$stage" "$ROOT/segmented/$mdir"         # the links only (no -r, no trailing slash)
[ "$rc" -eq 0 ] || exit "$rc"
table="$PROJ/features/${stage}_features.csv"
[ -s "$table" ] || { echo "fig7: the driver wrote no $table"; exit 5; }
echo "fig7: $table $(stat -c %s "$table") bytes, $(($(wc -l < "$table") - 1)) rows"

# Figure S1, MegaSeg (step 4 of reproducibility/regen_main/s1/bin/run_s1.sh, the workstation rerun) on Beaker.
# MegaSeg is not a `bfs batch` stage: the figures repo's runner (byte copy regen_main/s1/bin/run_tom20_megaseg.py,
# sha256 800ed2ad...) calls bfs2.segmentation.megaseg_prediction on the denoised C1 T0001 of the S1 Beaker run,
# in a project folder of its own, as run_s1.sh's megaseg() does. job.sh sets DATA, JOB, PROJ (the delivered
# folder) and CSV. The route uploads, to /data/<run>/inputs/:
#   <scene>_C1_T0001.tif                         the denoised C1 T0001 of the s1_segment route's delivered project
#   <scene>_C1_T0001-...-im_instance_label.ome.tif   the published Nellie labels (the runner checks their shape only)
#   last.ckpt                                    the MegaSeg checkpoint (sha256 bd9ebc62...)
#   megaseg_source_processing_parameters_20260922.csv   the CSV the published run read (sha256 67506af7...)
#   run_tom20_megaseg.py                         the runner
# The runner reads its megaseg_* and voxel rows from <project>/configs/processing_parameters.csv and records that
# file's sha256 (receipt source_config), so the published CSV replaces the plan's rewritten copy there, as in the
# workstation rerun; the rewritten copy is kept beside it as processing_parameters.beaker_plan.csv.
set -euo pipefail
SCENE=3500008832_20260623_F7_10_S0
DEN=BROffsetCorrected_AttenuationCorrected_Denoised_Crop
NELLIE=${SCENE}_C1_T0001-ZYX-Z0p3_Y0p16_X0p16-ch0-im_instance_label.ome.tif
IN="$DATA/inputs"
for f in "${SCENE}_C1_T0001.tif" "$NELLIE" last.ckpt megaseg_source_processing_parameters_20260922.csv \
         run_tom20_megaseg.py; do
  [ -f "$IN/$f" ] || { echo "s1_megaseg: missing input $IN/$f"; exit 4; }
done
sha256sum "$IN/run_tom20_megaseg.py" "$IN/last.ckpt" "$IN/megaseg_source_processing_parameters_20260922.csv"
d="$PROJ/preprocessed/$DEN/$SCENE"
mkdir -p "$d/nellie_output/nellie_necessities"
cp -p "$IN/${SCENE}_C1_T0001.tif" "$d/"
cp -p "$IN/$NELLIE" "$d/nellie_output/nellie_necessities/"
mv "$PROJ/configs/processing_parameters.csv" "$PROJ/configs/processing_parameters.beaker_plan.csv"
cp -p "$IN/megaseg_source_processing_parameters_20260922.csv" "$PROJ/configs/processing_parameters.csv"
cp "$IN/run_tom20_megaseg.py" "$JOB/run_tom20_megaseg.py"
# the image's BFS checkout (job.sh runs from it), first on the path whatever else the environment installs
BFS_CHECKOUT=$(python -c 'import bfs2, pathlib; print(pathlib.Path(bfs2.__file__).resolve().parents[1])')
export PYTHONPATH="$BFS_CHECKOUT${PYTHONPATH:+:$PYTHONPATH}"
echo "bfs2 checkout $BFS_CHECKOUT"
python "$JOB/run_tom20_megaseg.py" --project "$PROJ" --checkpoint "$IN/last.ckpt" --device cuda:0
ls -l "$PROJ/segmented/structure_megaseg_denoised/$SCENE/"

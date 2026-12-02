#!/usr/bin/env bash
# Run a fig7_s1 route's generated job.sh on THIS workstation, on a few scenes, against a stand-in /data: the same
# plan (beaker_run.py plan, as regen.py runs it), the same job.sh and route script, a local GPU. Nothing is uploaded
# or submitted; nothing outside <scratch> is written (the inputs are symlinks into it).
#
#   bash local_job_test.sh <scratch> <stage folder name> [<scene> ...]      # Figure 7, one stage
#   bash local_job_test.sh <scratch> s1_megaseg <S1 project>                # S1 MegaSeg
#
# Needs: BFS_TEST_COMMIT (default f0dec5b6e, the v2.40.0 image's commit), a Python with bfs2's GPU dependencies on
# PATH as `python` (BFS_TEST_ENV, default $BFS_REPRO_ENV_BFS2_T114), CUDA_VISIBLE_DEVICES set to one free GPU,
# $BFS_REPRO_ENV_BASE (beaker-py) for the plan, and the VAST share mounted (the inputs are read from the archive).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
. "$repo/reproducibility/common/repro_settings.sh"
repro_archive
T=$1 what=$2 scenes=()
shift 2
[ ! -e "$T" ] || { echo "$T exists; give a new scratch folder"; exit 2; }
mkdir -p "$T/app" "$T/bin" "$T/node"
git -C "$repo" archive "${BFS_TEST_COMMIT:-f0dec5b6e}" bfs2 | tar -x -C "$T/app"
if [ -n "${BFS_TEST_ENV:-}" ]; then ln -s "$BFS_TEST_ENV/bin/python" "$T/bin/python"; else ln -s "$(repro_python BFS2_T114)" "$T/bin/python"; fi
BR="$(repro_python BASE) $repo/reproducibility/common/beaker_run.py"
F7F=$VAST_ARCHIVE/Fig7_mitotic_phase_classifier/inputs/Labelfree_8816_3D_BoundingBox/preprocessed
F7M=$VAST_ARCHIVE/Fig7_mitotic_phase_classifier/inputs/bfs_projects/3500008816/segmented/BROffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows
cd "$repo"
if [ "$what" = s1_megaseg ]; then
  run=s1_megaseg_test
  S1RUN=$1 SCENE=3500008832_20260623_F7_10_S0 DEN=BROffsetCorrected_AttenuationCorrected_Denoised_Crop
  S1MS=$VAST_ARCHIVE/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/regen_run_outputs/BFS_repro_main_20261027/republish_v5/s1/megaseg_project
  NELLIE=$S1MS/preprocessed/$DEN/$SCENE/nellie_output/nellie_necessities/${SCENE}_C1_T0001-ZYX-Z0p3_Y0p16_X0p16-ch0-im_instance_label.ome.tif
  CKPT=$VAST_ARCHIVE/Fig6_S1_S8-S11_TableS4_organoid_and_scaling/models/dev/megaseg_checkpoint/last.ckpt
  inputs=("$S1RUN/preprocessed/$DEN/$SCENE/${SCENE}_C1_T0001.tif" "$NELLIE" "$CKPT"
          reproducibility/regen_main/s1/params/megaseg_source_processing_parameters_20260922.csv
          reproducibility/regen_main/s1/bin/run_tom20_megaseg.py)
  ups=(); for f in "${inputs[@]}"; do ups+=(--upload "$f"); done
  $BR plan "$T/stage" --run "$run" --stages megaseg --allow-local \
    --params reproducibility/regen_main/s1/params/megaseg_source_processing_parameters_20260922.csv \
    --filelist reproducibility/regen_main/s1/params/file_list_s1.csv "${ups[@]}" --set br_path= \
    --script reproducibility/regen/jobs/fig7_s1/s1_megaseg.sh --job-scratch "$T/node/bfs_job" \
    --image latest --dest local --dest-name "fig7_s1_local_job_test/$run"
  mkdir -p "$T/data/$run/inputs"
  for f in "${inputs[@]}"; do ln -s "$(realpath "$f")" "$T/data/$run/inputs/$(basename "$f")"; done
else
  run=fig7_test_${what,,}
  stage=$what scenes=("$@")
  case $stage in
    *_Denoised_Crop) csv=reproducibility/fig7_mitotic/paper_params/features_denoised_nuclei_cell_20261028_131525.csv
                     extra=() ;;
    *) csv=reproducibility/fig7_mitotic/paper_params/features_three_stages_nuclei_20261031_113555.csv
       extra=(--set cls_pool_search_dir=) ;;
  esac
  $BR plan "$T/stage" --run "$run" --stages features --allow-local --params "$csv" \
    --filelist reproducibility/fig7_mitotic/paper_params/file_lists/file_list_20260808_213231.csv \
    --upload-subset "$F7F/$stage=reproducibility/regen/jobs/fig7_s1/stage_files_263scenes.txt" --upload "$F7M" \
    --upload reproducibility/fig7_mitotic/verification/run_features_8816.py --set "feat_input_source=preprocessed/$stage" \
    --set br_path= --set bead_path= --set seg_model_nuc= --set seg_model_cyto= --set cls_model_file= "${extra[@]}" \
    --script reproducibility/regen/jobs/fig7_s1/fig7_features.sh --job-scratch "$T/node/bfs_job" \
    --image latest --dest local --dest-name "fig7_s1_local_job_test/$run"
  for s in "${scenes[@]}"; do   # the listed scenes only: links to the files the route would upload
    mkdir -p "$T/data/$run/inputs/$stage/$s" "$T/data/$run/inputs/$(basename "$F7M")/$s"
    for c in 0 1; do
      ln -s "$F7F/$stage/$s/${s}_C${c}_T0001.tif" "$T/data/$run/inputs/$stage/$s/"
      ln -s "$F7M/$s/${s}_C${c}_T0001_cp_masks.tif" "$T/data/$run/inputs/$(basename "$F7M")/$s/"
    done
  done
  ln -s "$repo/reproducibility/fig7_mitotic/verification/run_features_8816.py" "$T/data/$run/inputs/"
fi
cp -a "$T/stage/project" "$T/data/$run/project"   # what `run` uploads to <run>/project
start=$(date +%s)
rc=0
env BFS_JOB_DATA="$T/data" BFS_JOB_APP="$T/app" FIG7_EXPECT_SCENES="${#scenes[@]}" PATH="$T/bin:$PATH" \
  bash "$T/stage/job.sh" > "$T/job.log" 2>&1 || rc=$?
echo "job.sh exit $rc after $(( $(date +%s) - start )) s; log $T/job.log; outputs $T/data/$run/out/"
tail -5 "$T/job.log"
ls "$T/data/$run/out/"
exit "$rc"

#!/bin/bash
# The CPU checks behind "Status on BFS main 1f79d49aa (2026-11-12)" in ../../README.md, as run on 2026-11-12.
# Nothing here uses a GPU or writes outside SCRATCH. Outputs: the *.out files beside this script.
set -u
G=$(cd "$(dirname "$0")/../.." && pwd)                       # reproducibility/fig6_liberali
V=$G/verification/main_1f79d49aa
MAIN=${MAIN:-/mnt/c/dev/bfs_wt_main_1f79d49}                  # a checkout of BFS main 1f79d49aa
PY=${PY:-/home/derekt/envs/bfs2-t114/bin/python}
SCRATCH=${SCRATCH:?a scratch folder for the CSV copies}
P=/mnt/d/BFS2_Projects/Project_Liberali_Organoid
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1

# 1. The pinned CSVs and projects/*.csv on main: columns, registered keys, migration, request builders.
(cd "$MAIN" && "$PY" - -- "$SCRATCH/csvcheck" "$G"/run/fig6_bfs_{denoised,raw}.csv "$G"/projects/*.csv \
  < "$V/check_csvs.py") 2>&1 | grep -v "^CuPy imported" | sed "s#$G/#fig6_liberali/#g" > "$V/check_csvs_1f79d49aa.out"

# 2. v23's outputs against expected/*_main*.sha256 (sha256_v23_outputs.out).
L=$P/sweeps/finetune/regen_main_lag1
for spec in "fig6_ft_dn/segmented ft_masks_denoised_main_T0001-0600" "fig6_ft_raw/segmented ft_masks_raw_main_T0001-0600" \
  "fig6_ft_dn/tracked ft_tracked_bfs_dn_main_lag1" "fig6_ft_raw/tracked ft_tracked_bfs_raw_main_lag1" \
  "hoct_ft_dn/RES ft_hoct_dn_main_RES" "hoct_ft_raw/RES ft_hoct_raw_main_RES"; do
  set -- $spec
  (cd "$L/$1" && sha256sum -c --quiet "$G/expected/$2.sha256") && echo "$2: OK" || echo "$2: FAILED"
done

# 3. The Beaker fig6_ft_dn delivery's SHA256SUMS against expected/ (beaker_fig6_ft_dn_v2.40.0_vs_expected.out):
#    for each expected file, count the delivered paths it lists and how many hashes are equal.
# 4. BC(2) of each build against the gold lineage (bc2_by_build.out): data/gold_ctc.csv of
#    $P/figure_preprocessing_ablation/{v9,v9_lag1,v9_main_lag1} and republish_v5/s11/compare_out/v9.
# 5. figure_pipeline/ against the published code_manifest.csv, and figures/figure_6.{pdf,svg} against the v23 build
#    (figure_pipeline_and_published.out), read with git show from a bfs-paper-figures checkout at b9e05d5.

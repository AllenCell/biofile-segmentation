#!/usr/bin/env bash
# check_dryrun.sh  --  prove run_bfs.sh / run_hoct.sh issue the commands the published runs executed.
# Reads the published logs from the VAST archive (one, logs/final_pass.log, is not archived and is read from
# F_TRACKING_FIGURE, default the workstation's F:\BFS_tracking_figure). Writes only to a temp dir.
#  1. BFS CTC: the published driver (original_scripts/bfs_ctc__work_regress.sh) with its job body
#     printed instead of run, against `run_bfs.sh --dry-run ctc` pointed at the published locations.
#  2. HOCT: the 'Running: <hoct CLI>' lines the harness logged for all 40 published HOCT runs, against
#     the '# hoct:' lines of `run_hoct.sh --dry-run`. Output folders are masked (the published runs
#     used four), everything else must match character for character.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
. "$HERE/../common/repro_settings.sh"
# The published commands name the workstation folders, and the dry runs below are compared with them as text, so
# F and D are those recorded spellings (never read). The logs are read from DV, FV and FL.
F=/mnt/f/BFS_tracking_figure D=/mnt/d/BFS_tracking_figure
DV=$VAST_NOT_RELEASED/CTC_Tracking_Data/BFS_tracking_figure
FV=$VAST_ARCHIVE/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_tracking_figure
FL=${F_TRACKING_FIGURE:-$F}
T=$(mktemp -d)
python3 - "$HERE/original_scripts/bfs_ctc__work_regress.sh" "$T/regress_echo.sh" "$D" "$DV" <<'EOF'
import sys
src = open(sys.argv[1]).read()
# the driver tests that its D: folders exist: point it at their VAST copy (its output is mapped back below)
src = src.replace(sys.argv[3], sys.argv[4])
src = src.replace('cd $tree && python -c "import bfs2;print(bfs2.__file__)"', ':').replace('mkdir -p $O\n', ':\n')
old = ('  timeout 10800 python scripts/benchmark_ctc_tracking.py run --ctc-root $root --out $O --methods bfs --datasets $ds '
       '--sequences $s $extra --bfs-param track_link_model=$(model $ds) > $O.$ds.$s.log 2>&1 || echo "FAIL $ds $s"; }')
assert old in src
src = src.replace(old, '  echo "' + old[2:-3].replace('"', '\\"') + '"; }')
open(sys.argv[2], 'w').write(src[: src.index('echo RUNS_DONE')])
EOF
PAR=1 bash "$T/regress_echo.sh" /home/derekt/bfs_wt/combined combined_r6 0 $DV/exp/r5_model/lodo | sed 's/  */ /g' \
  | sed "s#$DV#$D#g" > "$T/orig_bfs.txt"
env DATA_ROOT=$FL/CTC TRIC_ROOT=$DV/CTC/heldout TRIF_ROOT=$DV/CTC/dev OUT_CTC=$D/exp/combined_r6 OUT_TRIF=/unused \
  BFS_TREE=/home/derekt/bfs_wt/combined MODEL_DIR=$DV/exp/r5_model/lodo PY=python TIMEOUT=10800 \
  bash "$HERE/run_bfs.sh" --dry-run ctc | grep -v '^#' | sed -e "s#$DV#$D#g" -e "s#$FL/CTC#$F/CTC#g" > "$T/new_bfs.txt"
# PY and TIMEOUT are pinned to the published driver's values (an activated env's `python`, 10800 s): run_bfs.sh
# prints them into every command, so a caller who exported PY=/envs/bfs2/bin/python (as README step 3 does) or
# TIMEOUT got a false "DIFFER" before 2026-10-27.
rc=0
if diff "$T/orig_bfs.txt" "$T/new_bfs.txt"; then echo "BFS CTC: $(wc -l < "$T/new_bfs.txt") commands IDENTICAL"
else echo "BFS CTC: commands DIFFER from the published run" >&2; rc=1; fi

mask() { sed -e "s#$F/final/hoct/#<OUT>/#g" -e "s#$F/dev2d/hoct/#<OUT>/#g" -e "s#$F/final_heldout/hoct_clean/#<OUT>/#g" \
  -e "s#$D/final_trif/hoct_run/#<OUT>/#g" -e 's#/OUTC/#<OUT>/#g' -e 's#/OUTT/#<OUT>/#g'; }
cat $FL/logs/final_pass.log $FV/dev2d/hoct.*.log $FV/logs/hoct_final_heldout.log $DV/final_trif/hoct.log | grep -o 'Running: .*' \
  | sed 's/^Running: //' | mask | grep -v 'scaling/\|CE-x' | LC_ALL=C sort -u > "$T/orig_hoct.txt"
env DATA_ROOT=$F/CTC TRIC_ROOT=$D/CTC/heldout TRIF_ROOT=$D/CTC/dev OUT_CTC=/OUTC OUT_TRIF=/OUTT BFS_TREE=/x \
  HOCT_PY=/home/derekt/miniforge3/envs/hoct/bin/python HOCT_WRAPPER=$F/tools/hoct_cuda_first.py bash "$HERE/run_hoct.sh" --dry-run \
  | grep '^# hoct: ' | sed 's/^# hoct: //' | mask | LC_ALL=C sort -u > "$T/new_hoct.txt"
if diff "$T/orig_hoct.txt" "$T/new_hoct.txt"; then echo "HOCT: $(wc -l < "$T/new_hoct.txt") CLI calls IDENTICAL to the published logs"
else echo "HOCT: CLI calls DIFFER from the published logs" >&2; rc=1; fi
rm -rf "$T"
exit $rc

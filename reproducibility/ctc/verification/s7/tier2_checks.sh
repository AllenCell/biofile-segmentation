#!/usr/bin/env bash
# tier2_checks.sh -- CPU checks that tie Figure S7's frozen tables to the archived run and data.
#
#   PY=<bfs2 env python> bash tier2_checks.sh <figrepo> <empty scratch dir>
#
# Reads without writing: the VAST archive (D:\BFS_tracking_figure, moved there whole, and the curated HOCT runs and,
# since 2026-11-17, the September review inputs ctc_review_v2_2026-09-29/ of F:\BFS_tracking_figure), and
# F_TRACKING_FIGURE (default the workstation's F:\BFS_tracking_figure) for the one input the archive does not hold
# by design: the public CTC data (CTC/). Writes only <scratch>. About 3 min.
#  1. the four S7 source score CSVs on D: equal the copies in the figures repo and the hashes in
#     source_audit.json;
#  2. build_tables.py on the S7 BFS scores + the published HOCT/TRIF scores reproduces S7's
#     paired_scores.csv and metric_summary.csv value by value (negative control: the 175cfb187
#     published BFS scores must NOT match);
#  3. PSC 01, the one changed sequence, re-scored from its result files with py-ctcmetrics;
#  4. every S7 C/D published-context value equals its transcribed source row;
#  5. the package's own checks: check_dryrun.sh, build_tables.py --reference on the published runs,
#     models/SHA256SUMS, and the exit-1 paths of check_dryrun.sh and build_tables.py.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) PKG=$(cd "$HERE/../.." && pwd)
FIG=$(cd "$1" && pwd) S=$2 PY=${PY:-python3}
. "$PKG/../common/repro_settings.sh"
D=$VAST_NOT_RELEASED/CTC_Tracking_Data/BFS_tracking_figure
FV=$VAST_ARCHIVE/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_tracking_figure
F=${F_TRACKING_FIGURE:-/mnt/f/BFS_tracking_figure}
C=$FIG/data/ctc_review_2026-10-22_current
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$S"
rc=0
step() { echo; echo "== $*"; }
# check <wanted exit> <lines of output to show, 0 = all> <command...>: runs in this shell, so rc sticks.
check() {
  local want=$1 n=$2; shift 2
  "$@" > "$S/last.out" 2>&1; local got=$?
  grep -v '^Evaluate sequence' "$S/last.out" | if [ "$n" -gt 0 ]; then tail -n "$n"; else cat; fi
  if [ "$got" -ne "$want" ]; then echo "UNEXPECTED exit $got (wanted $want)"; rc=1; else echo "exit $got (as expected)"; fi
}
HOCT="--hoct-dir $FV/final/hoct $FV/dev2d/hoct $FV/final_heldout/hoct_clean"
TRIF="--trif-bfs $D/trif_compact/out/bfs/scores.csv --trif-hoct $D/trif_compact/out/hoct/scores.csv"

step "1. source score hashes (figures repo copy, D: run folder, source_audit.json)"
for f in scores_dev scores_heldout scores_training scores_tric; do
  a=$(sha256sum < "$C/source_scores/$f.csv" | cut -d' ' -f1)
  b=$(sha256sum < "$D/supp7_validation_20261022/bfs_ctc/$f.csv" | cut -d' ' -f1)
  r=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['validation']['source_scores'][sys.argv[2]])" "$C/source_audit.json" "$f.csv")
  if [ "$a" = "$b" ] && [ "$a" = "$r" ]; then echo "OK   $f.csv $a"; else echo "DIFF $f.csv repo=$a D=$b audit=$r"; rc=1; fi
done

step "2. build_tables.py on the S7 scores vs the S7 tables"
(cd "$PKG" && "$PY" -I build_tables.py --bfs-dir "$D/supp7_validation_20261022/bfs_ctc" $HOCT $TRIF --out "$S/s7_rebuild" | tail -4)
check 0 0 "$PY" -I "$HERE/compare_s7_tables.py" "$S/s7_rebuild" "$C"
echo "-- negative control: published 175cfb187 BFS scores"
(cd "$PKG" && "$PY" -I build_tables.py --bfs-dir "$D/exp/combined_r6" $HOCT $TRIF --out "$S/pub_rebuild" > /dev/null)
check 1 1 "$PY" -I "$HERE/compare_s7_tables.py" "$S/pub_rebuild" "$C"

step "3. fresh py-ctcmetrics score of PhC-C2DL-PSC 01"
check 0 0 "$PY" -I "$HERE/rescore_changed_sequence.py" "$D/supp7_validation_20261022/bfs_ctc" "$F/CTC"

step "4. published hidden-test context (panels C, D)"
check 0 0 "$PY" -I "$HERE/check_published_context.py" "$FIG/data/related_supplements/published_panel_scores.csv" \
  "$FV/ctc_review_v2_2026-09-29/inputs"
a=$(sha256sum < "$FIG/data/related_supplements/published_panel_scores.csv" | cut -d' ' -f1)
b=$(sha256sum < "$FV/ctc_review_v2_2026-09-29/published_panel_scores.csv" | cut -d' ' -f1)
# Compare in this shell: an rc=1 set inside $( ... ) would be lost with the subshell.
if [ "$a" = "$b" ]; then v=IDENTICAL; else v=DIFFER; rc=1; fi
echo "published_panel_scores.csv repo=$a review bundle=$b $v"

step "5a. check_dryrun.sh (archived inputs, then a copy with one changed driver flag)"
check 0 0 bash "$PKG/verification/check_dryrun.sh"
rm -rf "$S/broken" && mkdir -p "$S/broken" && cp -r "$PKG" "$S/broken/ctc"
sed -i 's/--out \$OUT_CTC --methods bfs"/--out $OUT_CTC --methods bfs --broken-flag"/' "$S/broken/ctc/run_bfs.sh"
check 1 2 bash "$S/broken/ctc/verification/check_dryrun.sh"

step "5b. build_tables.py --reference on the published runs, and its two failure paths"
cd "$PKG"
check 0 4 "$PY" -I build_tables.py --bfs-dir "$D/exp/combined_r6" $HOCT $TRIF --out "$S/pub_ref" \
  --reference "$FV/ctc_review_v2_2026-09-29"
mkdir -p "$S/empty_ref"
check 1 1 "$PY" -I build_tables.py --bfs-dir "$D/exp/combined_r6" $HOCT $TRIF --out "$S/neg1" \
  --reference "$S/empty_ref"
check 1 1 "$PY" -I build_tables.py --bfs-dir "$D/exp/combined_r6" $HOCT \
  --trif-bfs "$D/trif_compact/out/hoct/scores.csv" --trif-hoct "$D/trif_compact/out/hoct/scores.csv" --out "$S/neg2"

step "5c. models/SHA256SUMS"
cd "$PKG/models"
check 0 0 sha256sum -c SHA256SUMS
echo
echo "ALL: $([ $rc -eq 0 ] && echo PASS || echo FAIL)"
exit $rc

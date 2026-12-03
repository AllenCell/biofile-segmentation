#!/bin/bash
# Post step of route tableS3_cases: the Figure 5 scoring chain of the published-masks arm (reproducibility/fig5_lattice
# README, "3. Score") on case T3_4 (the release's `bfs batch --stages track` on the published rule E masks).
#
#   fig5_pubmasks_score.sh <case folder> <arm label> <out> <scratch>
#
# <case folder> holds tracked/<VARIANT>_tracked/stitched_with_metadata_S0/ (T3_4_original_pubmasks_main of the
# delivered run's local copy, or of republish_v5/tables3 for the dry run). CPU only; reads the case folder, the
# archived BFS and HOCT runs (the reviewed run pr777_lattice and the bead-filtered HOCT run, from the VAST archive)
# and this checkout's
# reproducibility/fig5_lattice; writes <out> (numbers, partial CTC, mapped review, logs) and <scratch> (the rebuilt
# 39-event partial CTC ground truth, ~10 min, not delivered).
#   - partial_ctc_eval.py --official: strict CTC division score of the 39 reference events (published BFS 37/39)
#   - map_review.py: carries the track-id-keyed review of pr777_lattice over to this run (exact where it holds)
#   - compute_fig5_numbers.py --mode both: every Figure 5 number; frozen mode against the frozen joint reference
#   - verify_numbers.py --mode frozen and --mode figure: against the 92 published values (exit 1 = differences)
# HOCT is not rerun (its arm is the archived run), so its partial CTC is the verified published one.
set -uo pipefail
CASE=${1:?case folder}; ARM=${2:?arm label}; OUT=${3:?out}; SCR=${4:?scratch}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
F5=$(cd "$HERE/../../../fig5_lattice" && pwd)
. "$HERE/../../../common/repro_settings.sh"
PY=${FIG5_PY:-}; [ -n "$PY" ] || PY=$(repro_python BFS2) || exit 2   # py-ctcmetrics 1.3.3 (for --official)
# D:\BFS_tracking_figure\exp\pr777_lattice and ...\lattice_hoct\beadfilt\hoct, archived
REVIEWED=${FIG5_REVIEWED_RUN:-$VAST_NOT_RELEASED/CTC_Tracking_Data/BFS_tracking_figure/exp/pr777_lattice/stitched_with_metadata_S0}
HOCT=${FIG5_HOCT_RUN:-$VAST_ARCHIVE/Fig1_Fig5_S7_TableS3_lattice_and_CTC_tracking/published_run_records/BFS_tracking_figure/lattice_hoct/beadfilt/hoct}
RUN="$CASE/tracked/FixedOffsetCorrected_AttenuationCorrected_Denoised_Crop_3d_flows_tracked"
mkdir -p "$OUT" "$SCR"
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
[ -s "$RUN/stitched_with_metadata_S0/tracking_data.json" ] || { echo "no tracking_data.json under $RUN"; exit 2; }
step() { local name=$1; shift; echo "== $name: $*"; "$@" > "$OUT/$name.log" 2>&1; local rc=$?; echo "   exit $rc"; tail -n 5 "$OUT/$name.log"; return $rc; }
cd "$F5/../.." || exit 2   # the BFS checkout root (the scripts put it first on sys.path)
rc=0
step build_partial_gt "$PY" "$F5/score/build_partial_gt.py" --out "$SCR/gt" || exit 2
step partial_ctc_bfs "$PY" "$F5/score/partial_ctc_eval.py" --gt "$SCR/gt" --bfs-run "$RUN/stitched_with_metadata_S0" \
    --out "$OUT/partial_bfs" --official || exit 2
step map_review "$PY" "$F5/map_review.py" --tracker BFS --reviewed-run "$REVIEWED" \
    --new-run "$RUN/stitched_with_metadata_S0" --review "$F5/review" --out "$OUT/review" || exit 2
step compute_numbers "$PY" "$F5/compute_fig5_numbers.py" --arm "$ARM" --bfs-run "$RUN/stitched_with_metadata_S0" \
    --hoct-run "$HOCT" --review "$OUT/review" --bfs-partial-ctc "$OUT/partial_bfs" \
    --hoct-partial-ctc "$F5/verification/published/partial_ctc_hoct" --out-dir "$OUT/numbers" || rc=1
step verify_frozen "$PY" "$F5/verify_numbers.py" "$OUT/numbers/fig5_numbers.csv" --mode frozen || rc=1
step verify_figure "$PY" "$F5/verify_numbers.py" "$OUT/numbers/fig5_numbers.csv" --mode figure || rc=1
exit $rc

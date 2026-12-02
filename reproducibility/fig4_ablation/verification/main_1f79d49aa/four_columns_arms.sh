#!/usr/bin/env bash
# The headless route's CSVs on a BFS checkout: each of the 10 segmentation pins as each of the four arms, converted
# with the Figure 2 guide's four_columns.py exactly as the guide's headless command does (input source(s) of the arm,
# seg_roi_extend_dim_edges=False), plus the recorded Beaker copy repeated and compared. CPU only; runs no BFS stage.
#   BFS=<BFS checkout> PY=<its python> OUT=<new folder> bash four_columns_arms.sh
# Then check them with pins_vs_registry.py (from $BFS):  $PY -B pins_vs_registry.py "$OUT"/F4_*.csv
set -euo pipefail
: "${BFS:?set BFS}" "${PY:?set PY}" "${OUT:?set OUT to a new folder}"
[ -e "$OUT" ] && { echo "OUT exists: $OUT"; exit 1; }
here=$(cd "$(dirname "$0")" && pwd); G=$(cd "$here/../.." && pwd); R=$(cd "$G/.." && pwd)
T=$R/fig2_h2b/verification/run_it_yourself; PP=$G/paper_params
mkdir -p "$OUT"; cd "$BFS"; export CUDA_VISIBLE_DEVICES=""
echo "BFS $(git rev-parse HEAD)"
label() { case $1 in raw) echo "Raw (no preprocessing)";; br) echo "Black Ref Subtracted";;
          br_atten) echo "Black Ref + Attenuation Corrected";; restored) echo "Black Ref + Attenuation + Denoised";; esac; }
n=0
for pin in "$PP"/F4_*_cellpose.csv; do
  b=$(basename "$pin" .csv)
  for st in raw br br_atten restored; do
    l=$(label $st)
    case $b in
      F4_H2B_*) "$PY" -I -B "$T/four_columns.py" "$pin" "$OUT/${b}_$st.csv" project_root=/tmp/P \
                  "seg_nuclei_input_source=$l" seg_roi_extend_dim_edges=False > /dev/null ;;
      *) "$PY" -I -B "$T/four_columns.py" "$pin" "$OUT/${b}_$st.csv" project_root=/tmp/P \
           "seg_nuclei_input_source=$l" "seg_cell_input_source=$l" seg_roi_extend_dim_edges=False > /dev/null ;;
    esac
    n=$((n + 1))
  done
done
echo "$n four-column copies in $OUT"
"$PY" -I -B "$T/four_columns.py" "$PP/F4_CAAX_cpsam_cellpose.csv" "$OUT/beaker_repeat.csv" seg_roi_extend_dim_edges=False
python3 -I - "$OUT/beaker_repeat.csv" "$R/regen_main/beaker/fig4_F3L_cpsam_br_atten/params/F4_CAAX_cpsam_cellpose_4col.csv" <<'EOF'
import csv, sys
a, b = ([r for r in csv.reader(open(p, encoding="utf-8", newline=""))] for p in sys.argv[1:3])
same = lambda i: [r[i] for r in a] == [r[i] for r in b]
desc = [x[0] for x, y in zip(a, b) if x[3] != y[3]]
print(f"repeat of the recorded Beaker copy: {len(a)} vs {len(b)} rows; Parameter {same(0)}, Value {same(1)}, "
      f"Stage {same(2)}; Description differs in {desc}")
EOF

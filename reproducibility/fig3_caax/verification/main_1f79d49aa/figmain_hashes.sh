#!/bin/bash
# Check that the files the PUBLISHED Figure 3, 3E/F companion, S4 and graphical abstract name still exist with the
# recorded bytes, and that the republish run's staged data is what the figures repo carries. CPU only, read only;
# writes only $WORK. Reads F: and D: (the republish run, D:\BFS_repro_main_20261027\republish_v5\fig3).
#   1. the 12 section sources in data/figure3_matched_review/metadata.json (4 images, 2 historical cpdino masks,
#      6 regenerated masks) and the 12 S4 masks in alternative_models.json: sha256sum -c;
#   2. the 400 masks stack_scores.csv scored (350 predictions + 50 restored-cpdino references): sha256sum -c;
#   3. republish_v5/fig3/stage/<dataset>/<file> against data/<dataset>/<file> of the figures ref, byte for byte.
#
#   FIGREPO=<bfs-paper-figures clone> REF=<ref, e.g. origin/main> WORK=<new folder> bash figmain_hashes.sh
set -u
: "${FIGREPO:?set FIGREPO}" "${REF:?set REF}" "${WORK:?set WORK}"
[ -e "$WORK" ] && { echo "WORK exists: $WORK"; exit 1; }
mkdir -p "$WORK"
STAGE=${STAGE:-/mnt/d/BFS_repro_main_20261027/republish_v5/fig3/stage}
show() { git -C "$FIGREPO" show "$REF:$1"; }
echo "== figures $REF = $(git -C "$FIGREPO" rev-parse --short=7 "$REF")"
fails=0
show data/figure3_matched_review/metadata.json | python3 -I -c '
import json, sys
m = json.load(sys.stdin)
for power, v in m["powers"].items():
    for key, s in v["metadata"]["sources"].items():
        print(f"{s['"'"'sha256'"'"']}  {s['"'"'path'"'"']}")' > "$WORK/sections.sha256"
show data/figure3_matched_review/alternative_models.json | python3 -I -c '
import json, sys
m = json.load(sys.stdin)
for model, d in m["models"].items():
    for power, s in d.items():
        for key, x in s.get("sources", {}).items():
            if isinstance(x, dict) and "path" in x:
                print(f"{x['"'"'sha256'"'"']}  {x['"'"'path'"'"']}")' > "$WORK/s4_masks.sha256"
show data/figure3_reference_options_2026-09-23/matched_cpdino/stack_scores.csv | python3 -I -c '
import csv, sys
seen = {}
for r in csv.DictReader(sys.stdin):
    for p, h in ((r["prediction_path"], r["prediction_sha256"]), (r["reference_path"], r["reference_sha256"])):
        assert seen.setdefault(p, h) == h, p
for p, h in sorted(seen.items()):
    print(f"{h}  {p}")' > "$WORK/scored_masks.sha256"
for list in sections s4_masks scored_masks; do
  n=$(wc -l < "$WORK/$list.sha256")
  if (cd / && sha256sum -c --quiet "$WORK/$list.sha256"); then echo "$list: $n/$n OK"; else echo "$list: FAILED"; fails=$((fails + 1)); fi
done
echo "== $STAGE against data/ at $REF"
same=0; diff=0
while IFS= read -r f; do
  a=$(sha256sum "$STAGE/$f" | cut -c1-64); b=$(show "data/$f" 2>/dev/null | sha256sum | cut -c1-64)
  if [ "$a" = "$b" ]; then same=$((same + 1)); echo "identical ${a:0:16} $f"; else diff=$((diff + 1)); echo "DIFFERS   ${a:0:16} $f"; fi
done < <(cd "$STAGE" && find figure3_matched_review figure3_reference_options_2026-09-23 -type f | sort)
echo "staged files identical to $REF: $same; different: $diff"
[ "$diff" = 0 ] || fails=$((fails + 1))
echo "== $fails failures"
[ "$fails" = 0 ]

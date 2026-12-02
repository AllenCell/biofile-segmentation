#!/usr/bin/env bash
# Re-check the existing hash manifests that datasets.csv points to, and that the figures repo's BUILD.json
# sources are all tracked in git. Read-only. Usage: FIGREPO=<bfs-paper-figures checkout> bash verify_manifests.sh
set -u
here="$(cd "$(dirname "$0")" && pwd)"
repro="$(cd "$here/.." && pwd)"
export GIT_OPTIONAL_LOCKS=0 CUDA_VISIBLE_DEVICES=
echo "## Figure 6 models: SHA256SUMS"
(cd /mnt/d/BFS2_Projects/Project_Liberali_Organoid/sweeps/finetune/regen/fig6_ft_dn/models && nice -n 15 sha256sum -c SHA256SUMS)
echo "## regen_test engines: SHA256SUMS.txt (relative lines resolve from regen_test/)"
(cd /mnt/d/BFS_tracking_figure/regen_test && nice -n 15 sha256sum -c engines/SHA256SUMS.txt)
echo "## F_final_figures engines: datasets_verification/sha256/F_final_figures_engines.sha256"
(cd /mnt/f/BFS_final_figures_20260921/engines && nice -n 15 sha256sum -c "$here/sha256/F_final_figures_engines.sha256")
echo "## CTC data_manifest.sha256: every listed file exists (training/heldout/dev on F:, TRIC and TRIF on D:)"
python3 - "$repro/ctc/data_manifest.sha256" <<'PY'
import os, sys
n = miss = 0
where = {"F": 0, "D": 0}
for line in open(sys.argv[1], encoding="utf-8"):
    if not line.strip():
        continue
    rel = line.split(None, 1)[1].strip()
    n += 1
    f = os.path.join("/mnt/f/BFS_tracking_figure/CTC", rel)
    d = os.path.join("/mnt/d/BFS_tracking_figure/CTC", rel)
    if os.path.isfile(f):
        where["F"] += 1
    elif os.path.isfile(d):
        where["D"] += 1
    else:
        miss += 1
        if miss <= 5:
            print("missing:", rel)
print(f"{n} entries; found on F: {where['F']}, on D: {where['D']}; missing {miss}")
PY
echo "## figures/BUILD.json sources tracked at the checked-out commit of $FIGREPO"
git -C "$FIGREPO" rev-parse HEAD
python3 - "$FIGREPO" <<'PY'
import json, subprocess, sys
repo = sys.argv[1]
src = json.load(open(f"{repo}/figures/BUILD.json"))["sources"]
tree = {}
for line in subprocess.run(["git", "-C", repo, "ls-tree", "-r", "-l", "HEAD"], capture_output=True, text=True).stdout.splitlines():
    meta, path = line.split("\t", 1)
    _, _, blob, size = meta.split()
    tree[path] = (blob, int(size))
tracked = [s for s in src if s in tree]
same = [s for s in tracked if tree[s][0] == src[s]]
data = [p for p in tree if p.startswith("data/")]
print(f"{len(src)} sources; {len(tracked)} tracked; {len(same)} with the recorded git blob")
print(f"tracked data/ files: {len(data)}, {sum(tree[p][1] for p in data)} bytes; all tracked files: {len(tree)}, {sum(v[1] for v in tree.values())} bytes")
PY
echo "## drive usage"
df -h /mnt/c /mnt/d /mnt/f
echo "## VAST mount"
mount | grep ' /mnt/vast_models '
echo "## git worktrees inside F:\\seg_boundary_alignment_score"
for d in /mnt/f/seg_boundary_alignment_score/bfs-paper-figures-*; do printf '%s: %s\n' "$(basename "$d")" "$(cat "$d/.git")"; done
echo "## reviewer sheets outside git"
u=/mnt/c/Users/derekt/Documents/GitHub/bfs-paper-figures
git -C "$u" check-ignore -v reviews/lattice-annotations-2026-10-06/user_annotations/ANNOTATE_BFS_DIVISIONS_AND_PARENTLESS.csv
sha256sum "$u"/reviews/lattice-annotations-2026-10-06/user_annotations/ANNOTATE_{BFS,HOCT}_DIVISIONS_AND_PARENTLESS.csv \
  "$FIGREPO"/data/lattice_tracking_2026-10-06/completed_{bfs,hoct}_review/annotations.csv
git -C /mnt/c/dev/BFS_cell_fragment_harmonization/BFS status --short --ignored review | head -3
echo "## new files are not ignored by the BFS repo's .gitignore"
cd "$repro/.." && for f in reproducibility/datasets.csv reproducibility/DATASETS.md $(cd "$repro" && find datasets_verification -type f | sed 's#^#reproducibility/#' | sort); do
  if git check-ignore -q "$f"; then echo "IGNORED: $f ($(git check-ignore -v "$f"))"; fi
done; echo "check-ignore done"

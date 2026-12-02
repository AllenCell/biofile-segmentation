#!/bin/bash
# Where the Figure 2-4 / S2-S5 mask code ef0a2c2b37f9 can be fetched from. Read-only:
# GitHub API (needs `gh auth`), `git ls-remote`, and `git cat-file` in local clones.
#   bash ef0a2c2_public.sh
set -u
export GIT_OPTIONAL_LOCKS=0
C=ef0a2c2b37f9a4fd5e45344a0dc69d41eb3f4b7e
B=archive/fig2-4-ef0a2c2b
gh api "repos/derekthirstrup/BFS/branches/$B" --jq '"github branch " + .name + " head " + .commit.sha'
gh api "repos/derekthirstrup/BFS/commits/$C" \
  --jq '"github commit " + .sha + " committed " + .commit.committer.date + " | " + (.commit.message | split("\n")[0])'
gh api "repos/derekthirstrup/BFS/compare/main...$C" \
  --jq '"github compare main...ef0a2c2: " + .status + ", merge base " + .merge_base_commit.sha[0:9] + ", ahead_by " + (.ahead_by|tostring)'
echo "git ls-remote: $(git ls-remote https://github.com/AllenCell/biofile-segmentation "refs/heads/$B")"
for R in /mnt/c/dev/BFS_gui_workstation_handoff/BFS /mnt/c/dev/BFS_cell_fragment_harmonization/BFS /mnt/c/dev/bfs_main/BFS; do
  echo "local $R: $(git -C "$R" cat-file -t $C 2>&1 | head -1)"
done
H=$(cd "$(dirname "$0")" && pwd)
echo "this BFS repo ($(git -C "$H" rev-parse --git-common-dir)): $(git -C "$H" cat-file -t $C 2>&1 | head -1); remote branches containing it: $(git -C "$H" branch -r --contains $C 2>&1 | tr -d ' ' | tr '\n' ' ')"
echo "ancestor of origin/main: $(git -C "$H" merge-base --is-ancestor $C origin/main && echo yes || echo no)"

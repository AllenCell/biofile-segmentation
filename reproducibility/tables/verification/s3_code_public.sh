#!/bin/bash
# Where the Table S3 / Figure 5 tracking code (14a93ff8b merge fix, 8ec5ffe75 rejoin fix) can be fetched from.
# Read-only: git ls-remote, the GitHub API (needs `gh auth`), and git merge-base in this BFS repo.
#   bash s3_code_public.sh
set -u
export GIT_OPTIONAL_LOCKS=0
H=$(cd "$(dirname "$0")" && pwd)
git ls-remote https://github.com/AllenCell/biofile-segmentation 'refs/heads/archive/fig5-*' 'refs/heads/fix/tracked-mask-lineage-consistency'
echo "branch fix/tracked-mask-lineage-consistency on GitHub: $(gh api repos/derekthirstrup/BFS/branches/fix/tracked-mask-lineage-consistency --jq .name 2>&1 | grep -o 'Branch not found\|^fix/.*' | head -1)"
gh pr view 842 --repo derekthirstrup/BFS --json state,headRefName,mergeCommit --jq '"PR #842 \(.state), head branch \(.headRefName), squash \(.mergeCommit.oid)"'
for c in 14a93ff8b823c42efc39d57d9135da8e4341fb3b 8ec5ffe7531d538c0e854ba8fa830ca4bab93acb; do
  inpr=$(gh api "repos/derekthirstrup/BFS/pulls/842/commits?per_page=100" --jq '.[].sha' | grep -c "^$c")
  echo "$c: in PR #842 commits $inpr; ancestor of origin/main: $(git -C "$H" merge-base --is-ancestor $c origin/main && echo yes || echo no)"
done

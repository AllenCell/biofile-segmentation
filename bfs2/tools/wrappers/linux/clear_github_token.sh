#!/usr/bin/env bash
# ============================================================================
#  clear_github_token.sh  (Linux/macOS)
#  Remove the cached GitHub SSO token (~/.bfs_github_token) that
#  2_build_filelists_from_issues.sh offered to save. Run when done to shrink the
#  security footprint.
# ============================================================================
set -uo pipefail

f="$HOME/.bfs_github_token"
if [ -f "$f" ]; then
  rm -f "$f" && echo "Removed $f"
else
  echo "$f not present - nothing to remove."
fi

echo "If you also exported GITHUB_TOKEN in your shell profile (~/.bashrc, ~/.zshrc, etc.),"
echo "remove that line too, then run:  unset GITHUB_TOKEN"

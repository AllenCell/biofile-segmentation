#!/usr/bin/env bash
# ============================================================================
#  2_build_filelists_from_issues.sh  (Linux/macOS)
#  Pull dataset-tracking GitHub issues, query FMS per barcode, and write each
#  dataset as a BFS-GUI project (configs/processing_parameters.csv +
#  paths_csv/file_list.csv, linux /allen paths) under <output-root>/<barcode>/.
#  Needs: aicsfiles installed, LabKey login, /allen mounted, a GitHub SSO token.
# ============================================================================
set -uo pipefail

SRC="${SRC:-$HOME/BFS2_main_source_aicsfiles/BFS}"
BFS="${BFS:-$HOME/BFS2_2.26.1_3.14/BFS}"
REPO="${REPO:-AllenCell/lumenoid-program}"
LABEL="${LABEL:-dataset}"
BASE_PARAMS="${BASE_PARAMS:-$BFS/configs/processing_parameters.csv}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$BFS/project}"

PY="$BFS/.venv/bin/python"; [ -x "$PY" ] || PY="$(command -v python3 || true)"
[ -n "$PY" ] && [ -x "$PY" ] || { echo "ERROR: no python found (set BFS or activate your env)"; exit 1; }
[ -f "$SRC/scripts/build_filelists_from_issues.py" ] || { echo "ERROR: driver not found under $SRC/scripts"; exit 1; }

echo "Which issues to build?  blank=all '$LABEL' issues;  69-76 range;  69,71,74 list;  69-76,!70;  or a barcode"
read -rp "  Issues [all]: " ISSUES
echo "Tuned processing_parameters.csv to use as the base (must EXIST before this build;"
echo "channels looked up per barcode from FMS). Do NOT point at a per-barcode build output."
read -rp "  Base params CSV [$BASE_PARAMS]: " x; BASE_PARAMS="${x:-$BASE_PARAMS}"
[ -f "$BASE_PARAMS" ] || { echo "ERROR: base params CSV not found: $BASE_PARAMS"; exit 1; }
read -rp "  Output root [$OUTPUT_ROOT]: " x; OUTPUT_ROOT="${x:-$OUTPUT_ROOT}"
read -rp "  Stacks per plate [all]: " SELECT_FIRST

# GitHub SSO token: reuse GITHUB_TOKEN, else prompt and offer to persist.
if [ -z "${GITHUB_TOKEN:-}" ]; then
  read -rsp "Enter GitHub SSO token (fine-grained PAT): " GITHUB_TOKEN; echo
  [ -n "$GITHUB_TOKEN" ] || { echo "ERROR: no token given"; exit 1; }
  read -rp "Save token to ~/.bfs_github_token so you don't re-enter it? [y/N] " ans
  if [ "${ans,,}" = "y" ]; then umask 077; printf '%s' "$GITHUB_TOKEN" > "$HOME/.bfs_github_token"; echo "  Saved (chmod 600)."; fi
fi
export GITHUB_TOKEN

ISSUES_ARG=(); [ -n "$ISSUES" ] && ISSUES_ARG=(--issues "$ISSUES")
SELECT_ARG=(); [ -n "$SELECT_FIRST" ] && SELECT_ARG=(--select-first "$SELECT_FIRST")

echo "Building from $REPO (label=$LABEL, issues=${ISSUES:-all}) ..."
# From WSL2, hand off FMS work to the Windows/pyenv Python (set BFS_WIN_PYTHON to its path).
WINPY_ARG=(); [ -n "${BFS_WIN_PYTHON:-}" ] && WINPY_ARG=(--python "$BFS_WIN_PYTHON")
"$PY" "$SRC/scripts/build_filelists_from_issues.py" "${WINPY_ARG[@]}" --repo "$REPO" --label "$LABEL" --skip-done \
    "${ISSUES_ARG[@]}" --base-params "$BASE_PARAMS" --output-root "$OUTPUT_ROOT" \
    --channels-scope fl+bf --canonical-variant linux --variants windows,linux,beaker \
    --file-type nd2,czi "${SELECT_ARG[@]}" || { echo "Build reported failures"; exit 1; }

# Remember where we built so 3/4/5 default here.
printf '%s' "$OUTPUT_ROOT" > "$HOME/.bfs_labelfree_root"
echo "Done. Per-dataset BFS projects under $OUTPUT_ROOT/<barcode>/  (configs/, paths_csv/, <barcode>.channel_map.csv)"

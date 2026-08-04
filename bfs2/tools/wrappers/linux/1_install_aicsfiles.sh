#!/usr/bin/env bash
# ============================================================================
#  1_install_aicsfiles.sh  (Linux/macOS)
#  One-time: install the internal aicsfiles (FMS) client into the BFS env so the
#  "pull from GitHub issues" step can query FMS. Prompts for both paths.
# ============================================================================
set -uo pipefail

BFS="${BFS:-$HOME/BFS2_2.26.1_3.14/BFS}"
AICSFILES_SRC="${AICSFILES_SRC:-$HOME/aicsfiles-python}"

read -rp "BFS install dir (contains .venv/) [$BFS]: " x; BFS="${x:-$BFS}"
read -rp "aicsfiles source dir (contains pyproject.toml) [$AICSFILES_SRC]: " x; AICSFILES_SRC="${x:-$AICSFILES_SRC}"

PY="$BFS/.venv/bin/python"; [ -x "$PY" ] || PY="$(command -v python3 || true)"
[ -n "$PY" ] && [ -x "$PY" ] || { echo "ERROR: no python found (set BFS or activate your env)"; exit 1; }
[ -f "$AICSFILES_SRC/pyproject.toml" ] || { echo "ERROR: no pyproject.toml at $AICSFILES_SRC"; exit 1; }

echo "Installing aicsfiles from $AICSFILES_SRC into $(dirname "$(dirname "$PY")") ..."
"$PY" -m pip install -e "$AICSFILES_SRC" || { echo "pip install failed"; exit 1; }
"$PY" -c "import aicsfiles; print('aicsfiles OK')" || { echo "import still failing"; exit 1; }

echo "Installing imaging deps (bioio, bioio-nd2, scikit-image, scipy, matplotlib) ..."
# This installs into the installer's PINNED venv. All five packages — plus the numpy and
# torch they would drag — are already pinned in install/requirements/locked/, so constrain
# the install to the lockfile matching this interpreter. --upgrade-strategy only-if-needed
# on its own does NOT pin: pip may still move numpy/scipy whenever it decides an upgrade is
# "needed", which is precisely what takes them off the versions the CUDA/torch pins were
# resolved against.
PYTAG="$("$PY" -c 'import sys; print("py%d%d" % sys.version_info[:2])' 2>/dev/null || true)"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." 2>/dev/null && pwd || true)"
LOCK=""
for cand in "$REPO_ROOT/install/requirements/locked/${PYTAG}-linux.txt" \
            "$BFS/install/requirements/locked/${PYTAG}-linux.txt"; do
  [ -n "$PYTAG" ] && [ -f "$cand" ] && { LOCK="$cand"; break; }
done
LOCK_ARG=()
if [ -n "$LOCK" ]; then
  echo "  Constraining to $LOCK"
  LOCK_ARG=(--constraint "$LOCK")
else
  echo "  WARNING: no ${PYTAG:-py??}-linux lockfile found next to this script or under $BFS."
  echo "           Installing unconstrained — verify numpy/scipy afterwards if this venv is GPU-pinned."
fi
"$PY" -m pip install --upgrade-strategy only-if-needed "${LOCK_ARG[@]}" \
    bioio bioio-nd2 scikit-image scipy matplotlib || { echo "imaging-deps install failed"; exit 1; }
"$PY" -c "import bioio, bioio_nd2, skimage, scipy, matplotlib; print('imaging deps OK')" || { echo "import still failing"; exit 1; }
# Importing cleanly is not the same as a consistent dependency set — pip check catches a
# pin that was satisfied by moving something else.
"$PY" -m pip check || { echo "ERROR: pip check reports a broken dependency set after this install"; exit 1; }
echo "Done. Run this once."

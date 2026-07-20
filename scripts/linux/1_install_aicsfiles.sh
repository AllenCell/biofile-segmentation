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
"$PY" -m pip install bioio bioio-nd2 scikit-image scipy matplotlib || { echo "imaging-deps install failed"; exit 1; }
"$PY" -c "import bioio, bioio_nd2, skimage, scipy, matplotlib; print('imaging deps OK')" || { echo "import still failing"; exit 1; }
echo "Done. Run this once."

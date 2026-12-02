#!/bin/bash
# Pack a HOCT environment ($BFS_REPRO_ENV_HOCT: hoct 0.2.0, torch 2.11.0+cu128, PySCIPOpt 6.2.1; pins in
# ../../../env/hoct.pip.txt) into one tar for the fig6_hoct route. The Beaker image has no HOCT. The route uploads
# the archived tar (Fig6_S1_S8-S11_TableS4_organoid_and_scaling/scripts_and_settings/hoct_env/hoct_env.tar), made from
# the published arms' environment at /home/derekt/miniforge3/envs/hoct: the tar keeps the env's own prefix
# (hoct/...), so hoct_arms.sh unpacks it on the node and links it at that absolute path (its PREFIX), where every
# script shebang and conda prefix still holds. A tar made here from another prefix needs hoct_arms.sh's PREFIX set to
# it. Writes only <out>.tar and <out>.tar.sha256; refuses to overwrite.
#   bash make_hoct_env_tar.sh [<out>.tar, default $BFS_REPRO_LOCAL_ROOT/hoct_env/hoct_env.tar]
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/../../../common/repro_settings.sh"
repro_need BFS_REPRO_ENV_HOCT
ENV=${BFS_REPRO_ENV_HOCT%/}
[ -n "${1:-}" ] || repro_need BFS_REPRO_LOCAL_ROOT
OUT=${1:-$BFS_REPRO_LOCAL_ROOT/hoct_env/hoct_env.tar}
[ -e "$OUT" ] && { echo "$OUT exists; not overwriting"; exit 0; }
"$ENV/bin/python" -c "import hoct, torch, pyscipopt; print('hoct env ok', torch.__version__)"
mkdir -p "$(dirname "$OUT")"
tmp="$OUT.partial.$$"
tar -C "$(dirname "$ENV")" -cf "$tmp" "$(basename "$ENV")"
mv "$tmp" "$OUT"
(cd "$(dirname "$OUT")" && sha256sum "$(basename "$OUT")" > "$(basename "$OUT").sha256")
ls -l "$OUT"; cat "$OUT.sha256"

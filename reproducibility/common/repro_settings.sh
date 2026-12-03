# The reproduction guide's settings for bash scripts: source it, never run it.
#
#   . "$(git rev-parse --show-toplevel)/reproducibility/common/repro_settings.sh"
#   . "<this folder>/repro_settings.sh"
#
# Exports every setting of repro_settings.env (the defaults), overridden by the file $BFS_REPRO_SETTINGS names and
# then by the environment, exactly as repro_settings.py reads them; and sets
#   VAST_ARCHIVE   $BFS_REPRO_VAST_MOUNT/BFS_paper_2026 (derived, not a setting): the files released with the paper
#   VAST_NOT_RELEASED  $BFS_REPRO_VAST_MOUNT/BFS_paper_2026_not_released (derived): the rest of the archive, at the
#                  same relative paths (split off on 2026-12-02); the tracking workspace is complete there
#   REPRO_COMMON   this folder
# and these helpers:
#   repro_need NAME...           stop (exit 2) unless every named setting has a value
#   repro_python ENV             <BFS_REPRO_ENV_<ENV>>/bin/python (ENV: BASE, BFS2, BFS2_T114, ...), or stop
#   repro_vast PATH...           the archive copy of a workstation path (repro_settings.py vast), or stop
#   repro_archive                stop unless VAST_ARCHIVE is a folder (the share is mounted)
REPRO_COMMON=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
_repro_read() {  # <file> [only names already defined]: NAME=value lines
  local k v
  while IFS= read -r k || [ -n "$k" ]; do
    case "$k" in "" | "#"*) continue ;; esac
    v=${k#*=}
    k=${k%%=*}
    k=${k//[[:space:]]/}
    if [ -n "${2:-}" ] && [ -z "${_REPRO_DEFAULT[$k]+x}" ]; then
      echo "$1: $k is not a setting (repro_settings.env lists them)" >&2
      return 2
    fi
    _REPRO_DEFAULT[$k]=$v
  done < "$1"
}
declare -A _REPRO_DEFAULT=()
_repro_read "$REPRO_COMMON/repro_settings.env" || exit 2
if [ -n "${BFS_REPRO_SETTINGS:-}" ]; then
  _repro_read "${BFS_REPRO_SETTINGS/#\~/$HOME}" known || exit 2
fi
for _k in "${!_REPRO_DEFAULT[@]}"; do
  [ -n "${!_k+x}" ] || export "$_k=${_REPRO_DEFAULT[$_k]}"
done
unset _k
VAST_ARCHIVE="${BFS_REPRO_VAST_MOUNT%/}/BFS_paper_2026"
VAST_NOT_RELEASED="${BFS_REPRO_VAST_MOUNT%/}/BFS_paper_2026_not_released"

repro_need() {
  local n
  for n in "$@"; do
    case "${!n:-}" in
      "" | __*__)
        echo "$n is not set: export it, or put it in the file \$BFS_REPRO_SETTINGS names;" \
          "reproducibility/common/repro_settings.env says what it is" >&2
        exit 2
        ;;
    esac
  done
}
repro_python() {
  repro_need "BFS_REPRO_ENV_$1"
  local v="BFS_REPRO_ENV_$1"
  echo "${!v%/}/bin/python"
}
repro_archive() {
  [ -d "$VAST_ARCHIVE" ] || {
    echo "$VAST_ARCHIVE is not a folder: BFS_REPRO_VAST_MOUNT must be the mount point of \\\\allen\\aics\\bfs" >&2
    exit 2
  }
}
repro_vast() {
  python3 -I "$REPRO_COMMON/repro_settings.py" vast "$@" || exit 2
}

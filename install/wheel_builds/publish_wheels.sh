#!/usr/bin/env bash
# Print SHA256s and upload wheels to a release on the PUBLIC wheel host.
#
#   install/wheel_builds/publish_wheels.sh [--clobber] <release-tag> <wheel>...
#
# e.g. publish_wheels.sh tensorrt-wheels-v11.1.0.106 dist/tensorrt-11.1.0.106-cp314-cp314t-*.whl
#
# The installer downloads these anonymously from derekthirstrup/bfs2-wheels
# (PUBLIC_WHEEL_REPO in install/bfs2_installer.py), so local builds and CI
# builds feed the same release. Creates the release if it does not exist.
# Without --clobber an asset that already exists is an error (gh refuses), so
# re-publishing a pinned wheel by accident cannot silently change its SHA256.
#
# Needs `gh` authenticated with contents:write on the wheel repo (locally
# `gh auth login`; in CI GH_TOKEN=WHEELS_REPO_PAT). WHEELS_REPO overrides the repo.
set -euo pipefail

CLOBBER=()
if [ "${1:-}" = "--clobber" ]; then CLOBBER=(--clobber); shift; fi
TAG="${1:?usage: publish_wheels.sh [--clobber] <release-tag> <wheel>...}"
shift
[ "$#" -gt 0 ] || { echo "ERROR: no wheels given" >&2; exit 1; }
REPO="${WHEELS_REPO:-derekthirstrup/bfs2-wheels}"

for whl in "$@"; do
  case "${whl}" in
    *.whl) test -f "${whl}" || { echo "ERROR: ${whl} does not exist" >&2; exit 1; } ;;
    *) echo "ERROR: ${whl} is not a .whl" >&2; exit 1 ;;
  esac
done

echo "SHA256 (paste into install/bfs2_installer.py):"
sha256sum "$@"

if ! gh release view "${TAG}" --repo "${REPO}" >/dev/null 2>&1; then
  gh release create "${TAG}" --repo "${REPO}" --title "${TAG}" \
    --notes "Prebuilt wheels consumed by the BFS2 installer. Built by install/wheel_builds/ in derekthirstrup/BFS; pin the SHA256s in install/bfs2_installer.py."
fi
gh release upload "${TAG}" --repo "${REPO}" "${CLOBBER[@]}" "$@"
echo "Published to https://github.com/${REPO}/releases/tag/${TAG}"

#!/bin/bash
# =============================================================================
# BFS2 Models Image Build Script
# =============================================================================
# Packages a local models/ tree (Cellpose + label-free [+ classification]) into
# the standalone `bfs2-models` OCI image consumed by Dockerfile.full and the
# .github/workflows/docker-full.yml CI job (and by Beaker `--models-source`).
#
# Usage:
#   ./scripts/build_models_image.sh                         # build :v1 from C:\dev\models
#   ./scripts/build_models_image.sh /mnt/c/dev/models       # explicit source dir
#   ./scripts/build_models_image.sh 'C:\dev\models'         # Windows path (auto-converted)
#   ./scripts/build_models_image.sh --tag v2 --push         # tag + push to GHCR
#   ./scripts/build_models_image.sh --no-canonicalize       # keep legacy cellpose/ name
#
# Options:
#   --tag <tag>          Image tag (default: v1)
#   --owner <owner>      GHCR owner (default: derekthirstrup)
#   --push               docker push after building (needs `docker login ghcr.io`)
#   --no-canonicalize    Do NOT rename a legacy cellpose/ folder to
#                        segmentation_models/. Headless/Beaker runs resolve the
#                        weights path verbatim and won't find a cellpose/-named
#                        bundle, so this is opt-out, not the default.
#
# Why canonicalize? The Cellpose tree was renamed cellpose -> segmentation_models
# (commit 62d0ec30). The Streamlit UI tolerates the old name via a back-compat
# alias, but the headless segmentation path (orchestrator._resolve_model_path)
# resolves seg_model_* paths verbatim — so a baked image MUST use the canonical
# segmentation_models/ name to be discoverable in a Beaker job.
# =============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Defaults
MODELS_DIR=""
TAG="v1"
OWNER="derekthirstrup"
PUSH=false
CANONICALIZE=true

# Parse arguments (first non-flag positional is the models dir).
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag) TAG="$2"; shift 2 ;;
        --owner) OWNER="$2"; shift 2 ;;
        --push) PUSH=true; shift ;;
        --no-canonicalize) CANONICALIZE=false; shift ;;
        -h|--help) sed -n '2,33p' "$0"; exit 0 ;;
        --*) echo "Unknown option: $1" >&2; exit 1 ;;
        *) MODELS_DIR="$1"; shift ;;
    esac
done

# Default source: C:\dev\models (the dev machine's bundle location).
MODELS_DIR="${MODELS_DIR:-/mnt/c/dev/models}"

# Accept a Windows path (C:\dev\models) and translate it for WSL.
if [[ "$MODELS_DIR" == *:\\* ]] || [[ "$MODELS_DIR" == *:/* ]]; then
    if command -v wslpath >/dev/null 2>&1; then
        MODELS_DIR="$(wslpath -u "$MODELS_DIR")"
    else
        echo "ERROR: Windows path given but wslpath unavailable: $MODELS_DIR" >&2
        exit 1
    fi
fi

if [[ ! -d "$MODELS_DIR" ]]; then
    echo "ERROR: models directory does not exist: $MODELS_DIR" >&2
    exit 1
fi
MODELS_DIR="$(cd "$MODELS_DIR" && pwd -P)"

IMAGE="ghcr.io/${OWNER}/bfs2-models:${TAG}"

# -----------------------------------------------------------------------------
# Validate layout — fail fast rather than ship a bundle nothing can discover.
# -----------------------------------------------------------------------------
has_seg=false; has_legacy=false
[[ -d "$MODELS_DIR/segmentation_models" ]] && has_seg=true
[[ -d "$MODELS_DIR/cellpose" ]] && has_legacy=true

if [[ "$has_seg" == false && "$has_legacy" == false ]]; then
    echo "ERROR: no Cellpose tree found in $MODELS_DIR" >&2
    echo "       expected a 'segmentation_models/' (canonical) or 'cellpose/' (legacy) folder." >&2
    exit 1
fi
if [[ ! -d "$MODELS_DIR/labelfree" ]]; then
    echo "WARNING: no 'labelfree/' folder in $MODELS_DIR — label-free models will be absent." >&2
fi
if [[ ! -d "$MODELS_DIR/classification" && ! -d "$MODELS_DIR/classifiers" ]]; then
    echo "NOTE: no 'classification/' or 'classifiers/' folder in $MODELS_DIR — the classify step will have no bundled models." >&2
fi

# Canonicalize the legacy cellpose/ name so headless/Beaker discovery works.
if [[ "$has_legacy" == true && "$has_seg" == false ]]; then
    if [[ "$CANONICALIZE" == true ]]; then
        echo "Renaming legacy '$MODELS_DIR/cellpose' -> 'segmentation_models' (canonical name)."
        mv "$MODELS_DIR/cellpose" "$MODELS_DIR/segmentation_models"
    else
        echo "WARNING: bundling legacy 'cellpose/' name (--no-canonicalize)." >&2
        echo "         Headless/Beaker runs resolve seg_model_* paths verbatim and will NOT" >&2
        echo "         find this tree unless your params reference models/cellpose/..." >&2
    fi
fi

# -----------------------------------------------------------------------------
# Pick a container engine. Prefer docker; otherwise fall back to the daemonless
# podman / buildah, which build straight from a Dockerfile with no dockerd.
# -----------------------------------------------------------------------------
ENGINE=""
for e in docker podman buildah; do
    if command -v "$e" >/dev/null 2>&1; then ENGINE="$e"; break; fi
done
if [[ -z "$ENGINE" ]]; then
    echo "ERROR: no container engine found (need docker, podman, or buildah)." >&2
    exit 1
fi
# buildah builds Dockerfiles via 'bud' and has no create/export subcommands.
if [[ "$ENGINE" == "buildah" ]]; then
    BUILD_CMD=(buildah bud)
else
    BUILD_CMD=("$ENGINE" build)
fi

# -----------------------------------------------------------------------------
# Build. Context = the models dir itself (it lives outside the repo), with
# MODELS_SRC=. so Dockerfile.models copies the whole tree into /models. The
# companion Dockerfile.models.dockerignore (empty) lives next to the Dockerfile
# and disables the repo-wide .dockerignore for this build.
# -----------------------------------------------------------------------------
echo "============================================="
echo "Building BFS2 Models Image"
echo "============================================="
echo "  Engine: ${ENGINE}"
echo "  Source: ${MODELS_DIR}"
echo "  Image:  ${IMAGE}"
echo "  Push:   ${PUSH}"
echo "  Size:   $(du -sh "$MODELS_DIR" | cut -f1)"
echo "============================================="

"${BUILD_CMD[@]}" \
    -f "${REPO_ROOT}/Dockerfile.models" \
    --build-arg MODELS_SRC=. \
    -t "${IMAGE}" \
    "${MODELS_DIR}"

# -----------------------------------------------------------------------------
# Sanity-list the image contents. The image is FROM scratch (no shell), so
# export its filesystem and list the tree rather than running `ls` inside it.
# -----------------------------------------------------------------------------
echo ""
if [[ "$ENGINE" == "buildah" ]]; then
    echo "Image contents: skipped (buildah has no create/export; use 'skopeo inspect')."
else
    echo "Image contents (top of /models):"
    # A placeholder command is required by `podman create` for a FROM-scratch
    # image (docker tolerates none); the container is never started. Never let
    # this listing fail the script — the image is already built and committed.
    cid="$("$ENGINE" create "${IMAGE}" /nonexistent 2>/dev/null || true)"
    if [[ -n "$cid" ]]; then
        "$ENGINE" export "$cid" 2>/dev/null \
            | tar -tf - 'models/' 2>/dev/null \
            | grep -E '^models/[^/]+/$|^models/[^/]+/[^/]+/$' | sort | head -40 || true
        "$ENGINE" rm -f "$cid" >/dev/null 2>&1 || true
    else
        echo "  (skipped: could not create a listing container; image built OK)"
    fi
fi

echo ""
echo "Build complete: ${IMAGE}"

if [[ "$PUSH" == true ]]; then
    echo ""
    echo "Pushing ${IMAGE} ..."
    "$ENGINE" push "${IMAGE}"
    echo "Push complete."
    echo ""
    echo "Next: bake it into the runtime image via the docker-full.yml workflow"
    echo "  (Actions -> 'Docker Full Image' -> models_tag=${TAG}), or locally:"
    echo "  ${ENGINE} build -f Dockerfile.full \\"
    echo "    --build-arg MODELS_IMAGE=${IMAGE} \\"
    echo "    -t ghcr.io/${OWNER}/bfs2-gpu-full:${TAG} ."
else
    echo "Not pushed (pass --push to upload to GHCR after '${ENGINE} login ghcr.io')."
fi

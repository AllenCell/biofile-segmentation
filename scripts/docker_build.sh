#!/bin/bash
# =============================================================================
# BFS2 Docker Image Build Script
# =============================================================================
# Usage:
#   ./scripts/docker_build.sh --models-dir /mnt/c/dev/models              # Build with default tag
#   ./scripts/docker_build.sh --models-dir /mnt/c/dev/models --push       # Build and push to GHCR
#   ./scripts/docker_build.sh --models-dir /mnt/c/dev/models --tag v2.1.5 # Build with specific tag
#
# Every image bakes the models bundle (fine-tuned Cellpose weights in
# segmentation_models/, label-free models in labelfree/, classifiers/).
# --models-dir (or $BFS2_MODELS_BAKE_DIR) is required: the tree is copied into
# .models-bake inside the build context, as .github/workflows/docker.yml does,
# because COPY cannot reach a folder outside the context.
# =============================================================================

set -e

# Configuration
REGISTRY="ghcr.io/derekthirstrup"
IMAGE_NAME="bfs2-gpu"
PYTHON_VERSION="3.13"

# Parse arguments
PUSH=false
CUSTOM_TAG=""
MODELS_DIR="${BFS2_MODELS_BAKE_DIR:-}"
while [[ $# -gt 0 ]]; do
    case $1 in
        --push) PUSH=true; shift ;;
        --tag) CUSTOM_TAG="$2"; shift 2 ;;
        --python) PYTHON_VERSION="$2"; shift 2 ;;
        --models-dir) MODELS_DIR="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [ -z "$MODELS_DIR" ]; then
    echo "ERROR: no models bundle. Pass --models-dir <folder> (or set BFS2_MODELS_BAKE_DIR)." >&2
    echo "       Every image bakes segmentation_models/ and labelfree/; see docs/docker-beaker.md." >&2
    exit 1
fi
for sub in segmentation_models labelfree; do
    if [ -z "$(find "$MODELS_DIR/$sub" -type f 2>/dev/null | head -n 1)" ]; then
        echo "ERROR: $MODELS_DIR/$sub has no files; is --models-dir the models root?" >&2
        exit 1
    fi
done
# Staging deletes .models-bake first, so it must not be (or hold) the source.
STAGE_REAL="$(pwd -P)/.models-bake"
MODELS_REAL="$(cd "$MODELS_DIR" && pwd -P)"
case "$STAGE_REAL/" in "$MODELS_REAL"/*) OVERLAP=1 ;; esac
case "$MODELS_REAL/" in "$STAGE_REAL"/*) OVERLAP=1 ;; esac
if [ -n "${OVERLAP:-}" ]; then
    echo "ERROR: --models-dir $MODELS_DIR overlaps the staging folder $STAGE_REAL; pass the original models folder." >&2
    exit 1
fi
N_CLASSIFIERS=$(find "$MODELS_DIR/classification" "$MODELS_DIR/classifiers" -name '*.pkl' -type f 2>/dev/null | wc -l)
echo "Classifiers to bake: $N_CLASSIFIERS"

# docker where it exists, else podman (with the flags docker.yml builds with).
if command -v docker >/dev/null 2>&1; then
    CLI=docker; CLI_FLAGS=()
else
    CLI=podman; CLI_FLAGS=(--layers --format docker)
fi

# Determine tags
GIT_SHA=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")
VERSION=$(python -c "import re; print(re.search(r'version = \"(.+?)\"', open('pyproject.toml').read()).group(1))" 2>/dev/null || echo "dev")

if [ -n "$CUSTOM_TAG" ]; then
    FULL_TAG="${REGISTRY}/${IMAGE_NAME}:${CUSTOM_TAG}"
else
    FULL_TAG="${REGISTRY}/${IMAGE_NAME}:${VERSION}"
fi

SHA_TAG="${REGISTRY}/${IMAGE_NAME}:${GIT_SHA}"
LATEST_TAG="${REGISTRY}/${IMAGE_NAME}:latest"
LOCAL_TAG="${IMAGE_NAME}:latest"

echo "============================================="
echo "Building BFS2 Docker Image"
echo "============================================="
echo "  Version:  ${VERSION}"
echo "  Git SHA:  ${GIT_SHA}"
echo "  Python:   ${PYTHON_VERSION}"
echo "  Tags:     ${FULL_TAG}"
echo "            ${SHA_TAG}"
echo "            ${LATEST_TAG}"
echo "            ${LOCAL_TAG}"
echo "============================================="

# Stage the bundle inside the build context (.models-bake is gitignored).
echo "Staging models from ${MODELS_DIR} ..."
rm -rf .models-bake
mkdir -p .models-bake
cp -a "${MODELS_DIR}/." .models-bake/
rm -f .models-bake/.sync-manifest.json
echo "  $(find .models-bake -type f | wc -l) files, $(du -sh .models-bake | cut -f1)"

# Build
"$CLI" build "${CLI_FLAGS[@]}" \
    --build-arg PYTHON_VERSION="${PYTHON_VERSION}" \
    --build-arg MODELS_SRC=.models-bake \
    -t "${FULL_TAG}" \
    -t "${SHA_TAG}" \
    -t "${LATEST_TAG}" \
    -t "${LOCAL_TAG}" \
    -f Dockerfile \
    .

echo ""
echo "Build complete!"
echo "  Local:  ${LOCAL_TAG}"
echo "  Tagged: ${FULL_TAG}"

# Push if requested
if [ "$PUSH" = true ]; then
    echo ""
    echo "Pushing to ${REGISTRY}..."
    "$CLI" push "${FULL_TAG}"
    "$CLI" push "${SHA_TAG}"
    "$CLI" push "${LATEST_TAG}"
    echo "Push complete!"
fi

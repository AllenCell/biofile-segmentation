#!/bin/bash
# =============================================================================
# BFS2 Docker Image Build Script
# =============================================================================
# Usage:
#   ./scripts/docker_build.sh              # Build with default tag
#   ./scripts/docker_build.sh --push       # Build and push to GHCR
#   ./scripts/docker_build.sh --tag v2.1.5 # Build with specific tag
# =============================================================================

set -e

# Configuration
REGISTRY="ghcr.io/derekthirstrup"
IMAGE_NAME="bfs2-gpu"
PYTHON_VERSION="3.13"

# Parse arguments
PUSH=false
CUSTOM_TAG=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --push) PUSH=true; shift ;;
        --tag) CUSTOM_TAG="$2"; shift 2 ;;
        --python) PYTHON_VERSION="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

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

# Build
docker build \
    --build-arg PYTHON_VERSION="${PYTHON_VERSION}" \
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
    docker push "${FULL_TAG}"
    docker push "${SHA_TAG}"
    docker push "${LATEST_TAG}"
    echo "Push complete!"
fi

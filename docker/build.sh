#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
docker buildx build --load \
  --build-arg USER_UID="$(id -u)" --build-arg USER_GID="$(id -g)" \
  -t "${GOLD_IMAGE_TAG:-gold-slam:v2-cu128}" \
  -f "$ROOT_DIR/docker/Dockerfile" "$@" "$ROOT_DIR"

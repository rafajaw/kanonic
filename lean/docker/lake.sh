#!/usr/bin/env bash
# Run lake inside the K3-Q Lean image, with the repository mounted at /work.
# Usage: lean/docker/lake.sh build
#        lean/docker/lake.sh env lean K3Q/Primitives.lean
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec podman run --rm -i \
  -v "${repo}:/work:z" \
  -w /work/lean \
  k3q-lean \
  lake "$@"
